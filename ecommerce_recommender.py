from pathlib import Path

import pandas as pd
import numpy as np
import opendatasets as od
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

print("Downloading dataset...")
dataset_url = "https://www.kaggle.com/datasets/carrie1/ecommerce-data"
od.download(dataset_url)

csv_path = Path('ecommerce-data/data.csv')
if not csv_path.exists():
    csv_path = Path('ecommerce-data/Online Retail II.csv')
df = pd.read_csv(csv_path, encoding='ISO-8859-1').rename(
    columns={'CustomerID': 'Customer ID'}
)
print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.")


df = df[['Description', 'StockCode', 'InvoiceNo', 'Customer ID', 'Quantity']]
df = df.dropna(subset=['Customer ID', 'Description']).copy()
df['Customer ID'] = df['Customer ID'].astype(str).str.replace(r'\.0$', '', regex=True)

df = df[df['Quantity'] > 0]

print(f"After cleaning: {df.shape[0]} rows.")

user_item_matrix = df.pivot_table(
    index='Customer ID', columns='Description', values='Quantity', aggfunc='sum'
).fillna(0)

print("User-Item matrix created.")

print("Creating content-based similarity matrix...")

tfidf = TfidfVectorizer(stop_words='english')
product_desc = df[['Description']].drop_duplicates().reset_index(drop=True)
tfidf_matrix = tfidf.fit_transform(product_desc['Description'])


cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
product_indices = pd.Series(product_desc.index, index=product_desc['Description']).to_dict()

def content_based_recommender(product_name, top_n=5):
    if product_name not in product_indices:
        return "Product not found."
    idx = product_indices[product_name]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  
    recommended_products = [product_desc['Description'][i[0]] for i in sim_scores]
    return recommended_products


print("Creating collaborative filtering matrix...")
user_product_matrix = user_item_matrix
user_sim = cosine_similarity(user_product_matrix)
user_sim_df = pd.DataFrame(user_sim, index=user_product_matrix.index, columns=user_product_matrix.index)

def collaborative_recommender(customer_id, top_n=5):
    if customer_id not in user_sim_df.index:
        return "Customer ID not found."
    sim_scores = user_sim_df[customer_id].sort_values(ascending=False)[1:top_n+1]
    products_bought = user_item_matrix.loc[sim_scores.index].sum().sort_values(ascending=False)
    recommended_products = list(products_bought[products_bought > 0].head(top_n).index)
    return recommended_products


print("\n Content-based recommendations for 'WHITE HANGING HEART T-LIGHT HOLDER':")
print(content_based_recommender('WHITE HANGING HEART T-LIGHT HOLDER', top_n=5))

print("\n Collaborative recommendations for Customer ID '17850':")
print(collaborative_recommender('17850', top_n=5))

