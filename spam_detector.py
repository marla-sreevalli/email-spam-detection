import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("spam.csv")

# Convert labels to numbers (spam = 1, ham = 0)
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# Text Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Optional: print model accuracy (can remove for LinkedIn demo)
accuracy = accuracy_score(y_test, model.predict(X_test_vec))
print("Model Accuracy:", accuracy)

# User input
msg = input("Enter a message: ")
msg_vec = vectorizer.transform([msg])
result = model.predict(msg_vec)

# Print only SPAM or HAM
if result[0] == 1:
    print("SPAM")
else:
    print("HAM")
