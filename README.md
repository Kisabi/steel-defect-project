# steel-defect-project

Магистерская работа: сравнение GAN-архитектур (Pix2Pix, SPADE, StyleGAN2-ADA)
для генерации синтетических данных, улучшающих качество сегментации дефектов стали
(Severstal dataset).

См. docs/project_plan_v2.md для полного плана и обоснования.

## Быстрый старт

    docker compose -f docker/docker-compose.yml build
    docker compose -f docker/docker-compose.yml up -d
    docker compose -f docker/docker-compose.yml exec ml-dev bash

## Юпитер Лаб:
    docker compose -f docker/docker-compose.yml exec ml-dev jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

## mlflow
    mlflow ui --backend-store-uri sqlite:////opt/steel-defect-data/mlflow/mlflow.db --host 0.0.0.0 --port 5000



Фундаментальная литература
Hastie, T., Tibshirani, R., Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction. Springer.
Géron, A. (2019). Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow. O'Reilly Media.
//Burkov, A. (2019). The Hundred-Page Machine Learning Book.
Montgomery, D. C., Peck, E. A., & Vining, G. G. (2012). Introduction to Linear Regression Analysis. Wiley.
Truong, Q., et al. (2020). Housing Price Prediction via Improved Machine Learning Techniques. Procedia Computer Science, 174, 433–442.
Pai, P. F., & Wang, W. C. (2020). Using Machine Learning Algorithms to Predict the Prices of Real Estate. Sustainability, 12(15), 6175.
Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. Journal of Statistics Education, 19(3).

Официальная техническая документация
https://scikit-learn.org
https://pandas.pydata.org

Украинские академические источники
Згуровський, М. З., & Панкратова, Н. Д. (2007). Системний аналіз: підручник. Київ: Видавничий дім «Комунар».
Бойко, А. В., & Шевченко, О. М. (2021). Застосування методів машинного навчання для прогнозування вартості нерухомості. Вісник Національного університету «Львівська політехніка». Серія: Інформаційні системи та мережі, 91–98.


## Структура

- data/        — датасеты (raw / processed / splits), не в git
- src/         — весь код (datasets, gans, segmentation, metrics, demo)
- configs/     — YAML-конфиги под каждую модель
- experiments/ — результаты прогонов, MLflow-логи
- docs/        — план проекта, документация для диплома
