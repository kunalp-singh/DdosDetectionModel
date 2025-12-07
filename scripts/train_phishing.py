import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

print("Training Phishing model...")
df = pd.read_csv("/Users/sam/Projects/EPICS Project/datasets/phishing_site_urls.csv")

df['len'] = df['URL'].str.len()
df['dots'] = df['URL'].str.count('\\.')
df['hyphens'] = df['URL'].str.count('-')
df['https'] = df['URL'].str.startswith('https').astype(int)

X = df[['len', 'dots', 'hyphens', 'https']]
y = (df['Label'] == 'bad').astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = lgb.LGBMClassifier()
model.fit(X_train, y_train)

model.booster_.save_model("/Users/sam/Projects/EPICS Project/models/phishing_lightgbm.txt")
print(f"Phishing Model trained – Accuracy: {model.score(X_test, y_test):.1%}")