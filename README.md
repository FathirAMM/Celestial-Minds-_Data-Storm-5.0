# Celestial Minds: Data Storm 5.0

Team Celestial Minds' entry for the Data Storm 5.0 Kaggle competition: predict each
customer's **cluster category (1 to 6)** from their luxury, fresh and dry sales and their
outlet city.

## What's here

- `Celestial_Minds (1).ipynb`: the original notebook (data cleaning, charts, Random Forest).
- `pipeline.py`: the same steps as one script you can run again, without Colab or a GPU.
- `tests/`: tests for the cleaning rules.

## Run it

Download `train_kaggle.csv` and `test_kaggle_new.csv` from the competition page, then:

```bash
pip install -r requirements.txt
python pipeline.py train_kaggle.csv test_kaggle_new.csv --out submission.csv
# quicker try on 10% of the training rows:
python pipeline.py train_kaggle.csv --sample 0.1
```

It prints the accuracy on a held-out 20% of the training data (with a per-class report),
then trains on all rows and writes `submission.csv` (`Customer_ID`, `cluster_category`).

## Cleaning rules

1. Fix the `cluster_catgeory` typo in the column name.
2. Turn the sales columns into numbers; text such as `abc` becomes empty and is later
   filled with the column mean.
3. Keep only rows whose category is a whole number from 1 to 6, with a customer ID and city.
4. Test rows are never dropped, so every customer gets a prediction.

## Model

One scikit-learn `Pipeline`: mean imputation for sales, one-hot encoding for the city, then a
Random Forest (200 trees). Because it's one pipeline, test data goes through exactly the same
steps as training data. The notebook's 99.97% accuracy came from training on only 1% of the
rows and testing on a 20% split; the script reports accuracy on a stratified 20% split.

## Tests

```bash
python -m unittest discover -s tests -v
```

The data files are not in the repo (they belong to the competition), and `*.csv` is git-ignored.
