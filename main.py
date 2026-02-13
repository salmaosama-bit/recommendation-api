import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import xgboost as xgb
from sklearn.model_selection import train_test_split
import joblib
import warnings
from fastapi import FastAPI
from pydantic import BaseModel

warnings.filterwarnings('ignore')

app = FastAPI()

# 1. قراءة الداتا
file_path = "augmented_data.xlsx"
df = pd.read_excel(file_path, sheet_name='Sheet1')
df['order_id'] = df['order_id'].astype(int)
df['product_id'] = df['product_id'].astype(str)

# 2. User-Item Matrix
df['interaction'] = df['quantity']
user_item = df.pivot_table(index='order_id', columns='product_id', values='interaction', fill_value=0)
user_item_sparse = csr_matrix(user_item.values)

# 3. Item Similarity
item_similarity = cosine_similarity(user_item_sparse.T)
item_sim_df = pd.DataFrame(item_similarity, index=user_item.columns, columns=user_item.columns)

def get_candidates(item_id, top_n=50):
    if item_id not in item_sim_df.index:
        return []
    sim_scores = item_sim_df[item_id].sort_values(ascending=False)
    return sim_scores.iloc[1:top_n+1].index.tolist()

# 4. Features
product_popularity = user_item.sum(axis=0)
product_avg_price = df.groupby('product_id')['price_egp'].mean()

def create_rank_features(df, user_item_matrix):
    data = []
    for order_id in user_item_matrix.index:
        bought_items = user_item_matrix.loc[order_id][user_item_matrix.loc[order_id] > 0].index
        for item in bought_items:
            row = {
                'order_id': order_id,
                'item_id': item,
                'label': 1,
                'popularity': product_popularity[item],
                'avg_price': product_avg_price[item],
                'user_activity': user_item_matrix.loc[order_id].sum(),
            }
            data.append(row)
        not_bought = user_item_matrix.loc[order_id][user_item_matrix.loc[order_id] == 0].index
        not_bought_sample = np.random.choice(not_bought, size=min(5 * len(bought_items), len(not_bought)), replace=False)
        for item in not_bought_sample:
            row = {
                'order_id': order_id,
                'item_id': item,
                'label': 0,
                'popularity': product_popularity[item],
                'avg_price': product_avg_price[item],
                'user_activity': user_item_matrix.loc[order_id].sum(),
            }
            data.append(row)
    return pd.DataFrame(data)

features_df = create_rank_features(df, user_item)

# 5. XGBoost Model
model_path = "xgboost_model.pkl"
try:
    model = joblib.load(model_path)
except FileNotFoundError:
    X = features_df.drop(['order_id', 'item_id', 'label'], axis=1)
    y = features_df['label']
    train_idx, test_idx = train_test_split(features_df['order_id'].unique(), test_size=0.2, random_state=42)
    train_mask = features_df['order_id'].isin(train_idx)
    test_mask = features_df['order_id'].isin(test_idx)
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    groups_train = features_df[train_mask].groupby('order_id').size().values
    groups_test = features_df[test_mask].groupby('order_id').size().values
    model = xgb.XGBRanker(objective='rank:pairwise', random_state=42, learning_rate=0.1, n_estimators=200, max_depth=4, subsample=0.8, colsample_bytree=0.8, eval_metric='ndcg')
    model.fit(X_train, y_train, group=groups_train, eval_set=[(X_test, y_test)], eval_group=[groups_test], verbose=True)
    joblib.dump(model, model_path)

# 6. Recommendation Function
def recommend_for_order(order_id, top_k=5):
    if order_id not in user_item.index:
        return {"error": "Order not found"}
    bought_items = user_item.loc[order_id][user_item.loc[order_id] > 0].index
    candidates = set()
    for item in bought_items:
        candidates.update(get_candidates(item, top_n=20))
    if not candidates:
        return {"error": "No recommendations"}
    rank_data = []
    for cand in candidates:
        row = {
            'popularity': product_popularity.get(cand, 0),
            'avg_price': product_avg_price.get(cand, 0),
            'user_activity': user_item.loc[order_id].sum(),
        }
        rank_data.append(row)
    rank_df = pd.DataFrame(rank_data)
    scores = model.predict(rank_df)
    sorted_idx = np.argsort(scores)[::-1][:top_k]
    top_items = [list(candidates)[i] for i in sorted_idx]
    top_names = df[df['product_id'].isin(top_items)]['product_name'].unique().tolist()
    return {"recommendations": top_names}

# 7. API Endpoints
class OrderRequest(BaseModel):
    order_id: int
    top_k: int = 5

@app.post("/recommend")
def get_recommendations(request: OrderRequest):
    return recommend_for_order(request.order_id, request.top_k)
