# ЛР 24. NLP: как компьютер читает отзывы

## Цель
Освоить токенизацию, TF-IDF и текстовый классификатор; отличать классическую модель от трансформера.

## Запуск
1. Открыть эту папку в VS Code.
2. Создать .venv, выбрать интерпретатор .venv, установить зависимости из requirements.txt.
3. Запустить `python main.py`.

## Самостоятельные задания
Заполните результаты и выводы для каждого из трёх заданий из методички.

## Проверка и ограничения
Укажите фактические результаты, ошибки, режим запуска и что модель не умеет.

## Быстрый запуск и контроль
В VS Code откройте именно папку этой работы. В терминале выполните:

```text
python --version
python -m venv .venv
```
Выберите интерпретатор .venv через Python: Select Interpreter и откройте новый терминал. Затем:

```text
python -m pip install -r requirements.txt
python main.py
```

Исходные 32 искусственных отзыва дают 8 тестовых записей; контрольная accuracy 0.125 (1 из 8), случайный/постоянный класс на сбалансированном тесте даёт ориентир 0.5. Это не ошибка установки. Опишите причины, не подменяйте метки прогнозом. Сравнение двух вариантов признаков выполняйте на validation.

## Сдача
# Шаг 1. Прочитайте набор отзывов
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv('reviews.csv')
print(df.head(3))
print('Классы:', df['label'].value_counts().to_dict())
print('Слова:', df['text'].iloc[0].lower().split())
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25,
    stratify=df['label'], random_state=42)


pipe = make_pipeline(TfidfVectorizer(ngram_range=(1,2)),
                     LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test,pred),3))
print('Матрица:', confusion_matrix(y_test,pred,labels=[0,1]))
vec = pipe.named_steps['tfidfvectorizer']
print('Словарь:', len(vec.get_feature_names_out()))
print('Форма:', vec.transform(X_test).shape)


examples = ['отличная игра', 'плохая игра',
            'не плохая игра', 'ну просто гениально зависает']
for text, label, probs in zip(examples, pipe.predict(examples),
                              pipe.predict_proba(examples)):
    print(text, '->', label, 'p(1)=', round(probs[1],3))


print("\n" + "="*50)
print("06 / САМОСТОЯТЕЛЬНАЯ ПРАКТИКА")
print("="*50)

# ==========================================
# ЗАДАНИЕ 1. Новые слова
# ==========================================
print("\n--- ЗАДАНИЕ 1: Новые слова ---")
examples_task1 = [
    "потрясающая графика и отличный геймплей, рекомендую",          # позитивный
    "ужасные баги, игра вылетает каждые пять минут, не скачивайте", # негативный
    "ну да, конечно, это абсолютный шедевр, просто аплодирую стоя, пока мой компьютер плавится" # саркастический
]

for text in examples_task1:
    pred = pipe.predict([text])[0]
    probs = pipe.predict_proba([text])[0]
    print(f"Отзыв: '{text}'\n -> Метка: {pred}, p(1)={round(probs[1], 3)}\n")

# ==========================================
# ЗАДАНИЕ 2. Слова или пары
# ==========================================
print("\n--- ЗАДАНИЕ 2: Слова или пары ---")

X_new_train, X_val, y_new_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, stratify=y_train, random_state=42
)

pipe_uni = make_pipeline(
    TfidfVectorizer(ngram_range=(1,1)),
    LogisticRegression(max_iter=1000, random_state=42)
)
pipe_uni.fit(X_new_train, y_new_train)
acc_uni = accuracy_score(y_val, pipe_uni.predict(X_val))
pred_uni_text = pipe_uni.predict(["не плохая игра"])[0]

pipe_bi = make_pipeline(
    TfidfVectorizer(ngram_range=(1,2)),
    LogisticRegression(max_iter=1000, random_state=42)
)
pipe_bi.fit(X_new_train, y_new_train)
acc_bi = accuracy_score(y_val, pipe_bi.predict(X_val))
pred_bi_text = pipe_bi.predict(["не плохая игра"])[0]

print(f"Unigram (1,1) Validation Accuracy: {round(acc_uni, 3)}")
print(f"Unigram прогноз для 'не плохая игра': {pred_uni_text}")
print(f"Bigram  (1,2) Validation Accuracy: {round(acc_bi, 3)}")
print(f"Bigram  прогноз для 'не плохая игра': {pred_bi_text}")

# ==========================================
# ЗАДАНИЕ 3. Слова вне словаря
# ==========================================
print("\n--- ЗАДАНИЕ 3: Слова вне словаря ---")
test_word = ["квазипиксель"]
nnz_count = vec.transform(test_word).nnz
prediction = pipe.predict(test_word)[0]
probs_word = pipe.predict_proba(test_word)[0]

print(f"Число ненулевых элементов (nnz) для 'квазипиксель': {nnz_count}")
print(f"Прогноз модели для 'квазипиксель': {prediction} (p(1)={round(probs_word[1], 3)})")

# ==========================================
# МИНИ-ЧЕЛЛЕНДЖ (на оценку «5»)
# ==========================================
print("\n--- МИНИ-ЧЕЛЛЕНДЖ ---")
edge_case = ["игра не не плохая"] # Двойное отрицание
print(f"Тестовая фраза: '{edge_case[0]}'")
print("Мой прогноз до запуска: 1 (позитивный), так как двойное отрицание математически должно давать позитив, но модель TF-IDF не понимает грамматику.")
pred_edge = pipe.predict(edge_case)[0]
print(f"Реальный прогноз модели: {pred_edge}")