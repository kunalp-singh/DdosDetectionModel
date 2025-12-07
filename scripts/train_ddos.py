import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Training DDoS model...")
df = pd.read_csv("/Users/sam/Projects/EPICS Project/datasets/sample_ddos.csv")

X = df[["FlowDuration", "Packets"]]
y = df["Label"].apply(lambda x: 1 if "DDoS" in x else 0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
X_train = StandardScaler().fit_transform(X_train)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(2,)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, verbose=1)

model.save("/Users/sam/Projects/EPICS Project/models/ddos_dnn.h5")
print("DDoS Model trained and saved!")