import os
import sqlite3
import joblib
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier


# СЕГМЕНТАЦИЯ КЛИЕНТОВ ПО УРОВНЮ РИСКА
SEGMENTS = {
    'low':    {'label': 'Низкий риск',
               'rec': 'Действий не требуется: клиент лоялен'},
    'medium': {'label': 'Средний риск',
               'rec': 'Мониторинг и мягкие стимулы: рассылки, бонусы'},
    'high':   {'label': 'Высокий риск',
               'rec': 'Срочное удержание: персональное предложение, скидка, звонок'},
}


def segment_of(prob: float) -> str:
    """Определяет сегмент клиента по вероятности оттока."""
    if prob < 0.35:
        return 'low'
    if prob < 0.65:
        return 'medium'
    return 'high'


# МОДУЛЬ ОБРАБОТКИ ДАННЫХ
class DataProcessor:
    """Класс очистки, кодирования и балансировки данных."""

    def __init__(self):
        self.encoders = {}

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        id_cols = [c for c in df.columns if 'id' in c.lower()]
        df = df.drop(columns=id_cols)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
        df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
        return df

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.encoders[col] = le
        return df

    def encode_row(self, row: dict) -> dict:
        encoded = {}
        for key, value in row.items():
            if key in self.encoders:
                encoded[key] = int(self.encoders[key].transform([str(value)])[0])
            else:
                encoded[key] = value
        return encoded

    def split(self, df: pd.DataFrame, test_size: float = 0.2):
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        return train_test_split(X, y, test_size=test_size,
                                random_state=42, stratify=y)

    def balance(self, X_train, y_train, method: str = 'smote'):
        if method == 'smote':
            smote = SMOTE(random_state=42)
            return smote.fit_resample(X_train, y_train)
        return X_train, y_train


# МОДУЛЬ ОБУЧЕНИЯ И ПРОГНОЗИРОВАНИЯ
class ChurnPredictor:
    """Класс жизненного цикла модели CatBoost."""

    def __init__(self):
        self.model = None
        self.metrics = {}
        self.method = None

    def train(self, X_train, y_train, method: str = 'smote'):
        params = dict(iterations=100, depth=6, learning_rate=0.1,
                      verbose=False, random_seed=42)
        if method == 'class_weights':
            params['auto_class_weights'] = 'Balanced'
        self.model = CatBoostClassifier(**params)
        self.model.fit(X_train, y_train)
        self.method = method
        return self.model

    def evaluate(self, X_test, y_test) -> dict:
        pred = self.model.predict(X_test)
        proba = self.model.predict_proba(X_test)[:, 1]
        self.metrics = {
            'accuracy': round(float((pred == y_test).mean()), 4),
            'precision': round(float(precision_score(y_test, pred)), 4),
            'recall': round(float(recall_score(y_test, pred)), 4),
            'f1': round(float(f1_score(y_test, pred)), 4),
            'roc_auc': round(float(roc_auc_score(y_test, proba)), 4),
            'method': self.method
        }
        return self.metrics

    def predict_one(self, features: dict) -> dict:
        df = pd.DataFrame([features])
        df = df[self.model.feature_names_]
        proba = float(self.model.predict_proba(df)[0][1])
        return {'churn_probability': round(proba, 4),
                'prediction': int(proba >= 0.5)}

    def save(self, path: str = 'models/churn_model.cbm'):
        os.makedirs('models', exist_ok=True)
        self.model.save_model(path)

    def load(self, path: str = 'models/churn_model.cbm'):
        self.model = CatBoostClassifier()
        self.model.load_model(path)


def try_load_model(processor: DataProcessor, predictor: ChurnPredictor) -> bool:
    if os.path.exists('models/churn_model.cbm'):
        predictor.load()
        if os.path.exists('models/encoders.pkl'):
            processor.encoders = joblib.load('models/encoders.pkl')
        return True
    return False


# БАЗА ДАННЫХ SQLite: ЖУРНАЛ ОБУЧЕНИЙ И ПРОГНОЗОВ
class DatabaseManager:
    """Класс работы с базой данных SQLite (файл churn.db)."""

    def __init__(self, path: str = 'churn.db'):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS trainings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dt TEXT NOT NULL,
                method TEXT NOT NULL,
                records INTEGER,
                churn_count INTEGER,
                accuracy REAL, precision REAL, recall REAL,
                f1 REAL, roc_auc REAL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                training_id INTEGER,
                client_no INTEGER,
                churn_probability REAL,
                prediction INTEGER,
                segment TEXT,
                FOREIGN KEY (training_id) REFERENCES trainings (id)
            );
        """)
        self.conn.commit()

    def add_training(self, method, records, churn_count, metrics) -> int:
        cur = self.conn.execute(
            """INSERT INTO trainings
               (dt, method, records, churn_count,
                accuracy, precision, recall, f1, roc_auc)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (datetime.now().strftime('%d.%m.%Y %H:%M'), method, records, churn_count,
             metrics['accuracy'], metrics['precision'], metrics['recall'],
             metrics['f1'], metrics['roc_auc']))
        self.conn.commit()
        return cur.lastrowid

    def add_predictions(self, training_id: int, results: list):
        self.conn.executemany(
            """INSERT INTO predictions
               (training_id, client_no, churn_probability, prediction, segment)
               VALUES (?,?,?,?,?)""",
            [(training_id, r['client'], r['churn_probability'],
              r['prediction'], r['segment']) for r in results])
        self.conn.commit()

    def get_history(self) -> list:
        cur = self.conn.execute("SELECT * FROM trainings ORDER BY id DESC LIMIT 20")
        return cur.fetchall()

    def get_predictions(self) -> list:
        row = self.conn.execute("SELECT MAX(id) FROM trainings").fetchone()
        if row[0] is None:
            return []
        cur = self.conn.execute(
            """SELECT client_no, churn_probability, prediction, segment
               FROM predictions WHERE training_id=?
               ORDER BY churn_probability DESC""", (row[0],))
        return cur.fetchall()


# ОБЪЯСНЕНИЯ И РЕКОМЕНДАЦИИ (ЭКСПЕРТНАЯ СИСТЕМА)
RISK_RULES = [
    {'check': lambda r: r['Contract'] == 'Month-to-month',
     'reason': lambda r: 'Помесячный контракт — договор можно расторгнуть в один клик',
     'rec': 'Предложить переход на контракт 12 месяцев со скидкой 10–15%'},
    {'check': lambda r: r['tenure'] <= 6,
     'reason': lambda r: f"Стаж всего {int(r['tenure'])} мес. — клиент ещё не «прижился»",
     'rec': 'Подключить онбординг: знакомство с услугами в первые месяцы'},
    {'check': lambda r: r['InternetService'] == 'Fiber optic',
     'reason': lambda r: 'Тариф Fiber optic — самый отточный сегмент (высокая цена и ожидания)',
     'rec': 'Проверить качество сервиса: предложить тест скорости и бонус лояльности'},
    {'check': lambda r: r['TechSupport'] == 'No' and r['InternetService'] != 'No',
     'reason': lambda r: 'Не подключена техподдержка — слабая привязанность к сервису',
     'rec': 'Подключить техподдержку бесплатно на 2 месяца'},
    {'check': lambda r: r['OnlineSecurity'] == 'No' and r['InternetService'] != 'No',
     'reason': lambda r: 'Не подключена онлайн-безопасность — слабая вовлечённость в экосистему',
     'rec': 'Предложить пакет «Безопасность» в составе подписки'},
    {'check': lambda r: r['PaymentMethod'] == 'Electronic check',
     'reason': lambda r: 'Оплата электронным чеком — нет настроенного автоплатежа',
     'rec': 'Предложить автоплатёж с небольшой скидкой за подключение'},
    {'check': lambda r: r['MonthlyCharges'] > 70,
     'reason': lambda r: f"Ежемесячная плата {r['MonthlyCharges']:.0f} $ — выше медианы базы (~70 $)",
     'rec': 'Проверить удовлетворённость ценой, предложить ревизию тарифа'},
]

RETENTION_RULES = [
    {'check': lambda r: r['Contract'] in ('One year', 'Two year'),
     'reason': lambda r: 'Долгосрочный контракт — высокая стоимость перехода к конкуренту'},
    {'check': lambda r: r['tenure'] >= 24,
     'reason': lambda r: f"Стаж {int(r['tenure'])} мес. — сформирована привычка и связь с компанией"},
    {'check': lambda r: r['PaymentMethod'] in ('Bank transfer (automatic)', 'Credit card (automatic)'),
     'reason': lambda r: 'Настроен автоплатёж — оплата не требует усилий от клиента'},
    {'check': lambda r: r['TechSupport'] == 'Yes' or r['OnlineSecurity'] == 'Yes',
     'reason': lambda r: 'Подключены дополнительные услуги — глубокая вовлечённость в экосистему'},
]


def explain_client(row: dict, prob: float) -> dict:
    """Экспертная система: объясняет прогноз и даёт рекомендации."""
    reasons, recs = [], []
    if prob >= 0.5:
        for rule in RISK_RULES:
            if rule['check'](row):
                reasons.append(rule['reason'](row))
                recs.append(rule['rec'])
        if not reasons:
            reasons.append('Явных факторов риска нет — модель выявила скрытую комбинацию признаков')
            recs.append('Провести опрос удовлетворённости клиента')
        summary = f'Клиент в зоне риска: вероятность оттока {prob * 100:.0f}%'
    else:
        for rule in RETENTION_RULES:
            if rule['check'](row):
                reasons.append(rule['reason'](row))
        if not reasons:
            reasons.append('Выраженных факторов риска не найдено — клиент стабилен')
        summary = f'Клиент в стабильной зоне: вероятность оттока {prob * 100:.0f}%'
    return {'summary': summary, 'reasons': reasons[:5], 'recommendations': recs[:4]}


def summarize_training(metrics: dict, counts: dict, method: str) -> str:
    """Автогенерация текстовой сводки результатов обучения для аналитика."""
    text = (f"Модель обучена методом «{method}» на {counts['total']} записях. "
            f"Качество: F1 = {metrics['f1']}, ROC-AUC = {metrics['roc_auc']}, "
            f"Recall = {metrics['recall']} (доля выявленных отточников). ")
    if metrics['f1'] >= 0.6:
        text += "Уровень F1 не ниже 0.6 — модель пригодна для практического применения. "
    else:
        text += "F1 ниже 0.6 — рекомендуется эксперимент с гиперпараметрами. "
    high_pct = counts['churn'] / counts['total'] * 100
    text += f"Доля клиентов с прогнозом оттока: {high_pct:.1f}%. "
    if high_pct > 20:
        text += "Рекомендуется запустить кампанию удержания для сегмента высокого риска."
    else:
        text += "Рисковый сегмент умеренный, достаточно планового мониторинга."
    return text


# ИИ-КОНСУЛЬТАНТ: GIGACHAT ПО КЛЮЧУ + АВТОНОМНЫЙ РЕЖИМ
class LLMConsultant:
    """Чат-консультант: с ключом отвечает через GigaChat (Сбер),
    без ключа или при сбое сети — автономный режим экспертной системы."""

    def __init__(self, api_key: str = ""):
        self.api_key = (api_key or "").strip()

    @property
    def connected(self) -> bool:
        return bool(self.api_key)

    def _system_prompt(self):
        return ("Ты — консультант модуля прогнозирования оттока клиентов. "
                "Отвечай кратко, по-русски, по темам: метрики (Accuracy, Precision, "
                "Recall, F1, ROC-AUC), SMOTE, взвешивание классов, CatBoost, "
                "сегментация клиентов, отток телеком-клиентов.")

    def ask(self, question: str) -> str:
        if not self.connected:
            return self._offline_answer(question)
        try:
            import requests
            import uuid
            import urllib3
            urllib3.disable_warnings()

            # Шаг 1: временный токен по ключу из кабинета Сбера
            # (ключ уже в Base64, подставляем в Basic как есть)
            token_resp = requests.post(
                "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
                headers={
                    "Authorization": f"Basic {self.api_key}",
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                    "RqUID": str(uuid.uuid4()),
                },
                data={"scope": "GIGACHAT_API_PERS"},  # для юрлица: GIGACHAT_API_B2B
                verify=False,
                timeout=30)
            token_resp.raise_for_status()
            token = token_resp.json()["access_token"]

            # Шаг 2: вопрос модели
            resp = requests.post(
                "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}",
                         "Content-Type": "application/json"},
                json={"model": "GigaChat",
                      "messages": [
                          {"role": "system", "content": self._system_prompt()},
                          {"role": "user", "content": question}]},
                verify=False,
                timeout=60)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return (f"⚠️ GigaChat недоступен ({type(e).__name__}). "
                    f"Проверьте ключ и интернет. "
                    f"Автономный режим: {self._offline_answer(question)}")

    def _offline_answer(self, q: str) -> str:
        """Автономный режим: база знаний экспертной системы."""
        q = q.lower()
        if 'recall' in q or 'полнот' in q:
            return ("Recall (полнота) — доля реальных отточников, которых нашла модель. "
                    "Для бизнеса это главная метрика: пропущенный отточник — упущенная выручка.")
        if 'precision' in q:
            return ("Precision — доля действительно уходящих среди тех, кого модель назвала "
                    "уходящими. Низкий Precision = деньги, потраченные на удержание лояльных.")
        if 'f1' in q:
            return ("F1 — гармоническое среднее Precision и Recall. В модуле это главная метрика "
                    "сравнения методов адаптации: одинаково штрафует пропуски и ложные тревоги.")
        if 'accuracy' in q:
            return ("Accuracy — общая доля верных ответов. При дисбалансе обманчива: модель, "
                    "предсказывающая всем «останется», даёт ~73.5%, но не находит ни одного отточника.")
        if 'smote' in q:
            return ("SMOTE генерирует синтетические примеры миноритарного класса: новые «ушедшие» "
                    "создаются между реальными соседями в пространстве признаков — модель учится их видеть.")
        if 'взвеш' in q or 'weight' in q:
            return ("Взвешивание классов (Class Weights) — второй метод адаптации: модели назначается "
                    "повышенный штраф за ошибку на редком классе. Данные не меняются, меняется цена ошибки.")
        if 'catboost' in q or 'бустинг' in q:
            return ("CatBoost — градиентный бустинг на деревьях решений: хорошо работает с "
                    "категориальными признаками и защищён от переобучения, поэтому выбран базовой моделью.")
        if 'gigachat' in q or 'llm' in q:
            return ("Консультант работает через GigaChat (Сбер): ключ вставляется в сайдбаре "
                    "в «Настройки ИИ». Без ключа или без интернета включается автономный режим "
                    "экспертной системы с базой знаний по теме проекта.")
        if 'сегмент' in q:
            return ("Клиенты делятся на 3 сегмента по вероятности оттока: низкий (<35%), "
                    "средний (35–65%) и высокий (>65%). У каждого сегмента свои рекомендации маркетингу.")
        if 'roc' in q or 'auc' in q:
            return ("ROC-AUC оценивает способность модели разделять классы независимо от порога: "
                    "0.5 — монетка, выше 0.8 — хорошо. Значение вашей модели видно в разделе «Журнал и статус».")
        return ("Автономный режим (ключ GigaChat не задан в сайдбаре). Отвечаю на вопросы про "
                "метрики (Accuracy, Precision, Recall, F1, ROC-AUC), SMOTE, взвешивание классов, "
                "CatBoost и сегментацию. Сформулируйте вопрос с одним из этих терминов.")