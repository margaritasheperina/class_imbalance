import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from core import (DataProcessor, ChurnPredictor, DatabaseManager,
                  try_load_model, segment_of, SEGMENTS,
                  explain_client, summarize_training, LLMConsultant)

st.set_page_config(page_title="Прогнозирование оттока", page_icon="📊", layout="wide")



# Создание объектов один раз на сессию
@st.cache_resource
def get_resources():
    processor = DataProcessor()
    predictor = ChurnPredictor()
    db = DatabaseManager()
    try_load_model(processor, predictor)  # анкета работает без переобучения
    return processor, predictor, db


processor, predictor, db = get_resources()

if 'last_results' not in st.session_state:
    st.session_state.last_results = None
if 'chat' not in st.session_state:
    st.session_state.chat = []

st.title("📊 Модуль прогнозирования оттока клиентов")
st.caption("Адаптация интеллектуальной системы к дисбалансу классов "
           "(SMOTE / Class Weights)")

page = st.sidebar.radio("Разделы", ["Анкета клиента", "Обучение модели",
                                    "Сегментация клиентов", "ИИ-консультант",
                                    "Журнал и статус"])
st.sidebar.markdown(f"**Модель загружена:** {'да ✅' if predictor.model else 'нет ❌'}")

# ---------- Настройки ИИ-консультанта ----------
with st.sidebar.expander("🤖 Настройки ИИ"):
    giga_key = st.text_input("API-ключ GigaChat (Сбер)", type="password")
    if giga_key:
        st.caption("Ключ задан: консультант отвечает через GigaChat")
    else:
        st.caption("Без ключа: автономный режим (экспертная система)")
consultant = LLMConsultant(api_key=giga_key)


# ФУНКЦИИ ПОСТРОЕНИЯ ГРАФИКОВ
def fig_distribution(results):
    stay = sum(1 for r in results if r['prediction'] == 0)
    churn = sum(1 for r in results if r['prediction'] == 1)
    total = stay + churn
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(['Останется', 'Уйдёт'], [stay, churn],
                  color=['#4CAF50', '#F44336'], edgecolor='black')
    for bar, v in zip(bars, [stay, churn]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + total * 0.01,
                f"{v}\n({v / total * 100:.1f}%)",
                ha='center', fontsize=11, fontweight='bold')
    ax.set_title('Прогнозируемое распределение оттока')
    ax.set_ylabel('Количество клиентов')
    ax.set_ylim(0, max(stay, churn) * 1.25)
    return fig


def fig_roc(y_true, proba):
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fpr, tpr, color='#FF9800', lw=2, label=f'Модель (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], '--', color='#9e9e9e', label='Случайное угадывание')
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.set_title('ROC-кривая модели')
    ax.legend(loc='lower right')
    return fig


def fig_importance(model, names):
    imp = model.get_feature_importance()
    pairs = sorted(zip(names, imp), key=lambda p: p[1])[-10:]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([p[0] for p in pairs], [p[1] for p in pairs],
            color='#2196F3', edgecolor='black')
    ax.set_title('Топ-10 признаков, влияющих на отток')
    ax.set_xlabel('Важность признака (%)')
    return fig


def fig_segments(counts: dict):
    order = ['low', 'medium', 'high']
    labels = [SEGMENTS[k]['label'] for k in order]
    values = [counts.get(k, 0) for k in order]
    colors = ['#4CAF50', '#FF9800', '#F44336']
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.pie(values, labels=labels, colors=colors, autopct='%1.1f%%',
           startangle=90, textprops={'fontsize': 11})
    ax.set_title('Структура базы по сегментам риска')
    return fig


def fig_comparison(m1, m2, name1, name2):
    keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    x = np.arange(len(keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - width / 2, [m1[k] for k in keys], width,
           label=name1, color='#2196F3')
    ax.bar(x + width / 2, [m2[k] for k in keys], width,
           label=name2, color='#FF9800')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_title('Сравнение методов адаптации к дисбалансу')
    return fig


# РАЗДЕЛ 1: АНКЕТА КЛИЕНТА (+ ИИ-объяснения)
if page == "Анкета клиента":
    st.header("👤 Анкета клиента: оценка риска оттока")
    st.write("Заполните данные клиента — модель покажет вероятность его ухода, "
             "сегмент риска и объяснение решения.")

    with st.form("anketa"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Пол", ["Female", "Male"])
            partner = st.selectbox("Наличие партнера", ["Yes", "No"])
            dependents = st.selectbox("Иждивенцы", ["No", "Yes"])
            senior = st.selectbox("Пенсионер", ["No", "Yes"])
            phone = st.selectbox("Телефонная линия", ["Yes", "No"])
            multi = st.selectbox("Несколько линий",
                                 ["No", "Yes", "No phone service"])
        with c2:
            internet = st.selectbox("Интернет-услуга", ["No", "DSL", "Fiber optic"])
            security = st.selectbox("Онлайн-безопасность",
                                    ["No", "Yes", "No internet service"])
            backup = st.selectbox("Онлайн-бэкап",
                                  ["No", "Yes", "No internet service"])
            protection = st.selectbox("Защита устройства",
                                      ["No", "Yes", "No internet service"])
            support = st.selectbox("Техподдержка",
                                   ["No", "Yes", "No internet service"])
            tv = st.selectbox("Потоковое ТВ",
                              ["No", "Yes", "No internet service"])
        with c3:
            movies = st.selectbox("Потоковые фильмы",
                                  ["No", "Yes", "No internet service"])
            contract = st.selectbox("Тип контракта",
                                    ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Бумажный счет", ["Yes", "No"])
            payment = st.selectbox("Способ оплаты",
                                   ["Electronic check", "Mailed check",
                                    "Bank transfer (automatic)",
                                    "Credit card (automatic)"])
            tenure = st.number_input("Стаж клиента, мес", 0, 72, 24)
            monthly = st.number_input("Ежемесячная плата, $", 0.0, 200.0, 75.0, 0.05)
            total = st.number_input("Общая сумма платежей, $", 0.0, 9000.0, 1800.0, 0.05)
        submitted = st.form_submit_button("Оценить риск оттока")

    if submitted:
        if predictor.model is None:
            st.error("Модель ещё не обучена. Выполните обучение "
                     "в разделе «Обучение модели».")
        else:
            row = {
                'gender': gender,
                'SeniorCitizen': 1 if senior == 'Yes' else 0,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': float(tenure),
                'PhoneService': phone,
                'MultipleLines': multi,
                'InternetService': internet,
                'OnlineSecurity': security,
                'OnlineBackup': backup,
                'DeviceProtection': protection,
                'TechSupport': support,
                'StreamingTV': tv,
                'StreamingMovies': movies,
                'Contract': contract,
                'PaperlessBilling': paperless,
                'PaymentMethod': payment,
                'MonthlyCharges': float(monthly),
                'TotalCharges': float(total),
            }
            encoded = processor.encode_row(row)
            res = predictor.predict_one(encoded)
            p = res['churn_probability']
            seg = segment_of(p)

            st.metric("Вероятность оттока", f"{p * 100:.1f}%")
            st.progress(min(p, 1.0))
            message = f"**Сегмент:** {SEGMENTS[seg]['label']}. {SEGMENTS[seg]['rec']}."
            if seg == 'high':
                st.error(message)
            elif seg == 'medium':
                st.warning(message)
            else:
                st.success(message)

            # ----- ИИ-объяснение прогноза (экспертная система) -----
            with st.expander("🤖 Почему такой прогноз? Объяснение и рекомендации ИИ"):
                expl = explain_client(row, p)
                st.write(f"**{expl['summary']}**")
                st.write("**Причины решения модели:**")
                for reason in expl['reasons']:
                    st.write(f"- {reason}")
                if expl['recommendations']:
                    st.write("**Рекомендации по удержанию клиента:**")
                    for rec in expl['recommendations']:
                        st.write(f"- {rec}")


# РАЗДЕЛ 2: ОБУЧЕНИЕ МОДЕЛИ (+ ИИ-сводка)
elif page == "Обучение модели":
    st.header("🛠 Обучение модели и анализ данных")
    file = st.file_uploader("CSV-файл с данными клиентов", type=["csv"])
    method = st.selectbox(
        "Метод адаптации к дисбалансу", ["smote", "class_weights"],
        format_func=lambda m: "SMOTE (синтетические примеры)"
        if m == "smote" else "Class Weights (взвешивание классов)")
    compare = st.checkbox("Сравнить SMOTE и Class Weights (обучить две модели)")

    if st.button("Рассчитать отток", type="primary"):
        if file is None:
            st.warning("Сначала загрузите CSV-файл с данными клиентов.")
        else:
            raw = pd.read_csv(file)
            if 'Churn' not in raw.columns:
                st.error("В файле нет столбца Churn — обучение невозможно.")
            else:
                with st.spinner("Обучение модели и расчёт прогнозов..."):
                    df = processor.clean(raw)
                    df = processor.encode(df)
                    X_tr, X_te, y_tr, y_te = processor.split(df)
                    Xb, yb = processor.balance(X_tr, y_tr, method)
                    predictor.train(Xb, yb, method)
                    metrics = predictor.evaluate(X_te, y_te)
                    predictor.save()
                    joblib.dump(processor.encoders, 'models/encoders.pkl')

                    X_all = df.drop('Churn', axis=1)[predictor.model.feature_names_]
                    proba = predictor.model.predict_proba(X_all)[:, 1]
                    preds = (proba >= 0.5).astype(int)
                    results = [
                        {'client': i + 1,
                         'churn_probability': round(float(p), 4),
                         'prediction': int(v),
                         'segment': segment_of(float(p))}
                        for i, (p, v) in enumerate(zip(proba, preds))
                    ]
                    test_proba = predictor.model.predict_proba(X_te)[:, 1]

                    tid = db.add_training(method, len(df), int(preds.sum()), metrics)
                    db.add_predictions(tid, results)
                    st.session_state.last_results = results

                st.success(f"Модель обучена методом «{method}» и сохранена. "
                           f"Результаты записаны в базу данных.")

                # ИИ-сводка для аналитика
                counts = {'total': len(results), 'churn': int(preds.sum())}
                with st.expander("🤖 Автоматическая сводка результатов для аналитика"):
                    st.write(summarize_training(metrics, counts, method))

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Accuracy", metrics['accuracy'])
                c2.metric("Precision", metrics['precision'])
                c3.metric("Recall", metrics['recall'])
                c4.metric("F1", metrics['f1'])
                c5.metric("ROC-AUC", metrics['roc_auc'])

                st.pyplot(fig_distribution(results))
                col1, col2 = st.columns(2)
                with col1:
                    st.pyplot(fig_roc(y_te, test_proba))
                with col2:
                    st.pyplot(fig_importance(predictor.model,
                                              list(predictor.model.feature_names_)))

                st.subheader("Клиенты с наибольшим риском оттока (топ-10)")
                top = pd.DataFrame(results).sort_values(
                    'churn_probability', ascending=False).head(10)
                st.dataframe(top, hide_index=True, use_container_width=True)

                if compare:
                    other = 'class_weights' if method == 'smote' else 'smote'
                    with st.spinner("Обучение второй модели..."):
                        second = ChurnPredictor()
                        Xb2, yb2 = processor.balance(X_tr, y_tr, other)
                        second.train(Xb2, yb2, other)
                        m2 = second.evaluate(X_te, y_te)
                    st.subheader(f"Сравнение методов: {method} против {other}")
                    st.pyplot(fig_comparison(metrics, m2, method, other))
                    keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
                    cmp_df = pd.DataFrame([
                        {'Метод': method, **{k: metrics[k] for k in keys}},
                        {'Метод': other, **{k: m2[k] for k in keys}},
                    ])
                    st.dataframe(cmp_df, hide_index=True, use_container_width=True)


# РАЗДЕЛ 3: СЕГМЕНТАЦИЯ КЛИЕНТОВ
elif page == "Сегментация клиентов":
    st.header("📊 Сегментация клиентов по уровню риска")
    results = st.session_state.last_results
    if results is None:
        rows = db.get_predictions()
        if rows:
            results = [{'client': r[0], 'churn_probability': r[1],
                        'prediction': r[2], 'segment': r[3]} for r in rows]

    if not results:
        st.info("Прогнозов пока нет. Выполните обучение модели "
                "в разделе «Обучение модели».")
    else:
        df = pd.DataFrame(results)
        counts = {k: int((df['segment'] == k).sum())
                  for k in ['low', 'medium', 'high']}

        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(fig_segments(counts))
        with col2:
            seg_rows = []
            for k in ['low', 'medium', 'high']:
                seg_rows.append({
                    'Сегмент': SEGMENTS[k]['label'],
                    'Клиентов': counts[k],
                    'Доля, %': round(counts[k] / len(df) * 100, 1),
                    'Рекомендации': SEGMENTS[k]['rec'],
                })
            st.dataframe(pd.DataFrame(seg_rows), hide_index=True,
                         use_container_width=True)

        st.subheader("Клиенты высокого риска (топ-20)")
        high = df[df['segment'] == 'high'].head(20)
        if high.empty:
            st.write("В сегменте высокого риска клиентов нет 🎉")
        else:
            st.dataframe(high, hide_index=True, use_container_width=True)


# РАЗДЕЛ 4: ИИ-КОНСУЛЬТАНТ (чат)
elif page == "ИИ-консультант":
    st.header("💬 ИИ-консультант")
    st.caption("Спрашивает про метрики, методы адаптации, CatBoost и сегментацию. "
               "С ключом GigaChat (сайдбар) отвечает через LLM, "
               "без ключа — автономный режим экспертной системы.")

    for role, text in st.session_state.chat:
        with st.chat_message(role):
            st.write(text)

    question = st.chat_input("Задайте вопрос консультанту...")
    if question:
        st.session_state.chat.append(("user", question))
        answer = consultant.ask(question)
        st.session_state.chat.append(("assistant", answer))
        st.rerun()

# РАЗДЕЛ 5: ЖУРНАЛ И СТАТУС
elif page == "Журнал и статус":
    st.header("📋 Журнал обучений и статус системы")
    c1, c2, c3 = st.columns(3)
    c1.metric("Модель загружена", "да" if predictor.model else "нет")
    c2.metric("Метод обучения", predictor.method or "—")
    hist = db.get_history()
    c3.metric("Обучений в журнале", len(hist))

    if hist:
        cols = ['ID', 'Дата и время', 'Метод', 'Записей', 'Уйдёт',
                'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
        st.dataframe(pd.DataFrame(hist, columns=cols), hide_index=True,
                     use_container_width=True)
        st.caption("Журнал хранится в базе данных SQLite (файл churn.db) "
                   "и сохраняется после перезапуска программы.")
    else:
        st.info("Журнал пуст — обучений ещё не было.")