# 🌐 Multi-Class Web Page Classification

> Автоматическая классификация веб-страниц по текстовому содержимому для систем контентной фильтрации

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![BERT](https://img.shields.io/badge/BERT-Transformers-green.svg)](https://huggingface.co/transformers/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF.svg)](https://www.kaggle.com/code/carissima95/multi-class-classification-of-web-pages)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Дипломный проект по курсу "Deep Learning" | Нетология, 2025**  
**Автор:** Артамонова Татьяна

---

## 📋 Содержание

- [О проекте](#-о-проекте)
- [Постановка задачи](#-постановка-задачи)
- [Данные](#-данные)
- [Методология](#-методология)
- [Результаты](#-результаты)
- [Установка и запуск](#-установка-и-запуск)
- [Структура проекта](#-структура-проекта)
- [Применение](#-применение)
- [Roadmap](#-roadmap)
- [Документация и ресурсы](#-Документация-и-ресурсы)

---

## 🎯 О проекте

Проект решает задачу **автоматической многоклассовой классификации веб-страниц** на основе их текстового содержимого. В эпоху, когда ежедневно создаются миллионы новых сайтов, автоматическая категоризация контента становится критически важной для:

- 🛡️ Систем контентной фильтрации и родительского контроля
- 🔍 Поисковых систем и каталогов
- 🎯 Рекламных платформ и таргетинга
- 🏢 Корпоративных firewall систем
- 📊 Аналитики и мониторинга веб-пространства

### Ключевые особенности

- ✅ Классификация по **16 категориям** контента
- ✅ **Macro F1-score: 0.93** (превышает целевой порог 0.90)
- ✅ Сравнение классического ML и Deep Learning подходов
- ✅ Готовая к production модель с быстрым inference
- ✅ Работает на CPU без GPU

---

## 🎓 Постановка задачи

### Проблема

Ручная категоризация миллионов новых сайтов в день физически невозможна. Существующие коммерческие решения могут быть дорогостоящими и недостаточно точными.

### Решение

Разработать AI-модель для автоматической классификации веб-страниц по их текстовому содержимому с высокой точностью.

### Цель

Создать модель машинного обучения, которая с точностью **Macro F1-score > 0.90** определяет одну из 16 категорий веб-контента.

### Метрика качества

**Macro F1-score** выбрана как основная метрика по следующим причинам:

- ⚖️ Одинаково учитывает качество для всех классов
- 🎯 Не позволяет модели игнорировать редкие категории
- 📊 Обеспечивает сбалансированную оценку точности и полноты
- ✅ Стандарт для несбалансированных датасетов

---

## 📊 Данные

### Источник

**Dataset:** [Website Classification on Kaggle](https://www.kaggle.com/datasets/hetulmehta/website-classification)

- **Размер:** 1,408 размеченных веб-страниц
- **Язык:** Английский
- **Формат:** CSV (URL, cleaned_text, category)

### Категории (16 классов)

| Категория | Описание |
|-----------|----------|
| 🌍 **Travel** | Путешествия, туризм, отели |
| 💼 **Business/Corporate** | Бизнес, корпоративные сайты |
| 🛒 **E-Commerce** | Интернет-магазины |
| 💻 **Computers & Technology** | IT, технологии, софт |
| 🏥 **Health** | Здоровье, медицина |
| 📰 **News** | Новостные порталы |
| ⚽ **Sports** | Спорт |
| 🎮 **Games** | Игры |
| 🛍️ **Shopping** | Шоппинг, покупки |
| 🎓 **Education** | Образование |
| 💬 **Social Media** | Социальные сети |
| 🍕 **Food** | Еда, рестораны |
| 📺 **Streaming Services** | Стриминг |
| 🎨 **Arts & Entertainment** | Искусство, развлечения |
| 💭 **Forums** | Форумы |
| 🔞 **Adult** | Взрослый контент |

### Особенности данных

#### ⚠️ Дисбаланс классов

```
Education:             117 (8.3%)
Business/Corporate:    115 (8.2%)
Travel:                112 (8.0%)
...
Forums:                 16 (1.1%)
Adult:                  16 (1.1%)
```

Наиболее частые категории представлены в **7-8 раз** чаще редких → критична метрика Macro F1.

#### 📝 Качество текста

- Тексты очищены от HTML-тегов
- Удалены специальные символы
- Нормализованы пробелы и переносы
- Длина варьируется от 50 до 5000+ слов

---

## 🔬 Методология

### Предобработка данных

```python
1. Lowercase conversion          # унификация регистра
2. Stop-words removal             # удаление служебных слов
3. Lemmatization                  # приведение к начальной форме
4. Special characters removal     # очистка от спецсимволов
```

### Разделение данных

- **Train:** 1,126 примеров (80%) — обучающая выборка
- **Test:** 282 примера (20%) — тестовая выборка
- **Метод:** Stratified split (сохраняет пропорции классов)

### Эксперименты

#### 🥇 Эксперимент 1: Baseline (TF-IDF + LinearSVC)

**Архитектура:**
```
Text → TF-IDF Vectorizer (5000 features) → LinearSVC → 16 classes
```

**Параметры:**
- TF-IDF: max_features=5000, ngram_range=(1,2)
- LinearSVC: C=1.0, max_iter=1000
- Время обучения: ~2 секунды

**Преимущества:**
- ✅ Простая и интерпретируемая
- ✅ Быстрое обучение и inference
- ✅ Не требует GPU
- ✅ Устойчива к дисбалансу классов

#### 🥈 Эксперимент 2: Deep Learning (BERT)

**Архитектура:**
```
Text → BERT Tokenizer → bert-base-uncased (fine-tuned) → Linear(768→16)
```

**Параметры:**
- Model: bert-base-uncased (110M параметров)
- Optimizer: AdamW, lr=2e-5
- Batch size: 16, epochs: 3
- Max sequence length: 128 tokens
- Время обучения: ~45 минут (GPU)

**Преимущества:**
- ✅ Понимает контекст
- ✅ Transfer learning
- ✅ State-of-the-art в NLP

---

## 🏆 Результаты

### Сравнение моделей

| Модель | Macro F1 | Precision | Recall | Inference Time | GPU Required |
|--------|----------|-----------|--------|----------------|--------------|
| **TF-IDF + LinearSVC** | **0.93** ⭐ | 0.94 | 0.93 | <1 ms | ❌ No |
| BERT (fine-tuned) | 0.87 | 0.88 | 0.87 | ~50 ms | ✅ Yes |

### 📈 Ключевые выводы

1. **🎯 Цель достигнута:** Baseline модель показала **Macro F1 = 0.93**, что превышает целевое значение 0.90

2. **🤔 Неожиданный результат:** Классическая модель ML **обогнала BERT** на 6% по F1-score

3. **💡 Инсайты:**
   - На небольших датасетах (<2K примеров) простые модели могут быть эффективнее
   - TF-IDF хорошо захватывает уникальные слова-маркеры категорий
   - LinearSVC устойчива к переобучению на малых данных
   - BERT показала критический провал на категории "Forums" (0 верных предсказаний)

4. **✅ Production модель:** Выбрана **TF-IDF + LinearSVC** благодаря:
   - Более высокой точности
   - Стабильности на редких классах
   - Скорости работы
   - Низким требованиям к ресурсам

### Confusion Matrix Analysis

**Baseline модель:** Лучше на частых и критичных классах
- ✅ Business: +3 верных предсказания
- ✅ Forums: +2 верных предсказания

**BERT модель:** Лучше на семантически сложных классах
- ✅ Computers & Technology: +2 верных предсказания
- ❌ Forums: критический провал (0/16)

---

## 🚀 Установка и запуск

### Требования

```bash
Python 3.8+
scikit-learn>=1.0
pandas>=1.3
numpy>=1.21
nltk>=3.6
matplotlib>=3.4
seaborn>=0.11
```

### Установка

```bash
# Клонировать репозиторий
git clone https://github.com/yourusername/web-classification.git
cd web-classification

# Установить зависимости
pip install -r requirements.txt

# Скачать NLTK данные
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

### Быстрый старт

```python
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Загрузить модель
with open('models/baseline_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Предсказать категорию
text = "Your web page text here..."
text_vectorized = vectorizer.transform([text])
prediction = model.predict(text_vectorized)
probability = model.decision_function(text_vectorized)

print(f"Predicted category: {prediction[0]}")
```

### Обучить модель с нуля

```bash
# Запустить тренировку
python train.py --data data/website_classification.csv --output models/

# Оценить модель
python evaluate.py --model models/baseline_model.pkl --test data/test.csv
```

---

## 📁 Структура проекта

```
web-classification/
│
├── data/
│   ├── website_classification.csv    # исходный датасет
│   ├── train.csv                      # обучающая выборка
│   └── test.csv                       # тестовая выборка
│
├── notebooks/
│   └── multi-class-classification.ipynb  # основной notebook
│
├── models/
│   ├── baseline_model.pkl             # обученная модель
│   └── tfidf_vectorizer.pkl           # векторизатор
│
├── src/
│   ├── preprocessing.py               # предобработка текста
│   ├── train.py                       # обучение модели
│   ├── evaluate.py                    # оценка модели
│   └── inference.py                   # предсказание
│
├── images/
│   ├── class_distribution.png         # распределение классов
│   ├── confusion_matrix.png           # матрица ошибок
│   └── wordclouds/                    # облака слов
│
├── requirements.txt                   # зависимости
├── README.md                          # документация
└── LICENSE                            # лицензия
```

---

## 💼 Применение

### Возможные сценарии использования

#### 1. 🛡️ Системы родительского контроля
Автоматическая фильтрация нежелательного контента для детей

#### 2. 🔍 Поисковые системы
Категоризация новых сайтов для улучшения релевантности поиска

#### 3. 🎯 Рекламные платформы
Определение категории сайта для точного таргетинга рекламы

#### 4. 🏢 Корпоративные Firewall
Блокировка доступа сотрудников к определенным категориям сайтов

#### 5. 📊 Мониторинг бренда
Отслеживание упоминаний компании в различных категориях сайтов

### Технические требования для production

- **CPU:** Любой современный процессор (x86_64)
- **RAM:** 512 MB для модели + данных
- **Storage:** ~100 MB для модели и зависимостей
- **Latency:** <10 ms на запрос
- **Throughput:** 1000+ запросов/сек на одном ядре

---

## 🗺️ Roadmap

### ✅ Completed (v1.0)

- [x] Сбор и анализ данных
- [x] Baseline модель (TF-IDF + LinearSVC)
- [x] Deep Learning модель (BERT)
- [x] Сравнительный анализ
- [x] Production-ready модель

### 🚧 In Progress (v1.1)

- [ ] Веб-интерфейс (Streamlit)
- [ ] REST API (FastAPI)
- [ ] Docker контейнеризация
- [ ] CI/CD pipeline

### 📅 Planned (v2.0)

**Краткосрочные планы (1-3 месяца):**

- [ ] Расширение датасета до 10,000+ примеров
- [ ] Batch processing для массовой классификации
- [ ] Экспорт модели в ONNX формат
- [ ] Кэширование частых запросов
- [ ] Мониторинг и логирование

**Среднесрочные планы (3-6 месяцев):**

- [ ] Расширение категорий (Crypto, AI/ML, Cybersecurity)
- [ ] Иерархическая классификация (категории → подкатегории)
- [ ] Multi-label classification (сайт → несколько категорий)
- [ ] Мультиязычная поддержка (русский, испанский)
- [ ] Active learning для улучшения на сложных примерах

**Долгосрочные планы (6-12 месяцев):**

- [ ] SaaS продукт для B2B клиентов
- [ ] Эксперименты с легкими BERT (DistilBERT, TinyBERT)
- [ ] Few-shot learning для новых категорий
- [ ] Интеграция с популярными браузерами (Chrome extension)

---

### Документация и ресурсы

7. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
8. [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
9. [NLTK Documentation](https://www.nltk.org/)
10. [Kaggle Dataset - Website Classification](https://www.kaggle.com/datasets/hetulmehta/website-classification)
    

## 👤 Автор

**Артамонова Татьяна**

- 🎓 Нетология - Deep Learning Course, 2025
- 💼 [Kaggle Notebook](https://www.kaggle.com/code/carissima95/multi-class-classification-of-web-pages)
- 📧 Email: a@data-sc.ru
- 🐙 GitHub: @Arta-DS

---

## 🙏 Благодарности

- **Нетология** за качественный курс по Deep Learning
- **Kaggle** за предоставление датасета
- **Scikit-learn** и **Hugging Face** за отличные библиотеки
- Сообщество Data Science за вдохновение и поддержку

---

## 📊 Статистика проекта

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![Stars](https://img.shields.io/github/stars/yourusername/web-classification?style=for-the-badge)
![Issues](https://img.shields.io/github/issues/yourusername/web-classification?style=for-the-badge)

---

<div align="center">

**⭐ Если проект был полезен, поставьте звезду!**

Made with ❤️ and 🐍 by Tatyana Artamonova

</div>
