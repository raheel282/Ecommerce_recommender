# E-commerce product recommendations

This project compares two ways to recommend products from retail transactions.

- **Similar products** use TF-IDF and cosine similarity to find related descriptions.
- **Customer recommendations** rank items by the quantities purchased by customers with similar buying histories.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ecommerce_recommender.py
```

The first run downloads [retail transactions from Kaggle](https://www.kaggle.com/datasets/carrie1/ecommerce-data). Provide your Kaggle credentials when prompted and keep them outside version control.

The script prints five suggestions for a sample product and for customer `17850`. The similarity matrices are held in memory, so larger datasets may require more RAM.
