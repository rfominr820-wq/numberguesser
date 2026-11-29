# numberguesser
Веб-приложение для распознавания нарисованной цифры моделью `best_model.pth`.

## Файлы
- `app.py` — Streamlit-приложение.
- `canvas_component/index.html` — компонент холста для рисования.
- `best_model.pth` — веса модели (должны лежать рядом с `app.py`).

## Установка
1. Откройте PowerShell в папке проекта:
   ```powershell
   cd "C:\Users\User\Desktop\машиное обучение"
   ```
2. Установите зависимости (если еще не установлены):
   ```powershell
   python -m pip install streamlit torch torchvision pillow numpy
   ```

## Запуск
```powershell
cd "C:\Users\User\Desktop\машиное обучение"
streamlit run app.py
```

После запуска откройте адрес, который покажет Streamlit (обычно `http://localhost:8501`).

## Использование
- Нарисуйте цифру на черном холсте.
- После отпускания левой кнопки мыши модель сделает предсказание.
- Справа отображаются: цифра, уверенность, вероятности по классам и статистика сессии.
- Кнопка `Очистить` очищает холст.
