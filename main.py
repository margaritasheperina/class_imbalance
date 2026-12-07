import io
import joblib
import pandas as pd
from contextlib import asynccontextmanager
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Form, HTTPException

from core import (DataProcessor, ChurnPredictor, DatabaseManager,
                  try_load_model, segment_of)


# СХЕМЫ ДАННЫХ ДЛЯ API
class ClientFeatures(BaseModel):
    """Признаки одного клиента (вход для внешних систем)."""
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: float
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionResponse(BaseModel):
    """Ответ с прогнозом."""
    churn_probability: float
    prediction: int
    segment: str
    verdict: str


processor = DataProcessor()
predictor = ChurnPredictor()
db = DatabaseManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель загружается при старте сервера
    try_load_model(processor, predictor)
    yield


app = FastAPI(
    title="Модуль прогнозирования оттока клиентов",
    description="REST API для внешних систем (CRM, email-рассылки). "
                "Интерфейс для людей — Streamlit-приложение (streamlit run app.py).",
    version="2.0",
    lifespan=lifespan)


def ensure_model_loaded():
    """Проверка: модель в памяти или на диске."""
    if predictor.model is None:
        if not try_load_model(processor, predictor):
            raise HTTPException(status_code=400,
                                detail="Модель не обучена. Обучите её в Streamlit-интерфейсе "
                                       "или через POST /train")


@app.get("/")
def root():
    """Проверка работоспособности сервиса."""
    return {"status": "ok",
            "docs": "/docs",
            "model_loaded": predictor.model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientFeatures):
    """Вероятность оттока одного клиента (для CRM и рассылок)."""
    ensure_model_loaded()
    row = processor.encode_row(client.model_dump())
    result = predictor.predict_one(row)
    seg = segment_of(result['churn_probability'])
    verdict = "Клиент склонен к оттоку" if result['prediction'] == 1 else "Клиент лоялен"
    return PredictionResponse(segment=seg, verdict=verdict, **result)


@app.post("/train")
async def train(file: UploadFile = File(...), method: str = Form("smote")):
    """Обучение модели на загруженном CSV (для автоматизации)."""
    try:
        raw = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=400,
                            detail="Ошибка чтения файла. Ожидается корректный CSV")
    if 'Churn' not in raw.columns:
        raise HTTPException(status_code=400,
                            detail="В файле нет столбца Churn — обучение невозможно")

    df = processor.clean(raw)
    df = processor.encode(df)
    X_train, X_test, y_train, y_test = processor.split(df)
    X_bal, y_bal = processor.balance(X_train, y_train, method=method)

    predictor.train(X_bal, y_bal, method=method)
    metrics = predictor.evaluate(X_test, y_test)
    predictor.save()
    joblib.dump(processor.encoders, 'models/encoders.pkl')

    X_all = df.drop('Churn', axis=1)[predictor.model.feature_names_]
    proba = predictor.model.predict_proba(X_all)[:, 1]
    preds = (proba >= 0.5).astype(int)
    results = [
        {'client': i + 1, 'churn_probability': round(float(p), 4),
         'prediction': int(v), 'segment': segment_of(float(p))}
        for i, (p, v) in enumerate(zip(proba, preds))
    ]
    tid = db.add_training(method, len(df), int(preds.sum()), metrics)
    db.add_predictions(tid, results)

    return {"message": "Модель обучена и сохранена", "metrics": metrics}


@app.get("/metrics")
def metrics():
    """Метрики последней обученной модели."""
    ensure_model_loaded()
    return predictor.metrics


@app.get("/history")
def history():
    """Журнал обучений из базы данных SQLite."""
    rows = db.get_history()
    cols = ['id', 'dt', 'method', 'records', 'churn_count',
            'accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    return {"history": [dict(zip(cols, r)) for r in rows]}


@app.get("/status")
def status():
    """Статус системы для мониторинга."""
    return {
        "status": "ok",
        "model_loaded": predictor.model is not None,
        "method": predictor.method,
        "metrics": predictor.metrics or None,
        "version": app.version,
    }