import pandas as pd

# Load dataset
data = pd.read_csv("spam.csv", encoding="latin-1")

# Remove unwanted columns
data = data[['v1', 'v2']]

# Rename columns
data.columns = ['label', 'message']

# Convert labels into numbers
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Display first 5 rows
print(data.head())

# Check for missing values
print(data.isnull().sum())
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Split features and labels
X = data['message']
y = data['label']

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Train the model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
# Test with a new message
new_message = ["Congratulations! You have won ₹50,000. Click here to claim your prize."]

# Convert message into TF-IDF features
new_message_vector = vectorizer.transform(new_message)

# Predict
prediction = model.predict(new_message_vector)

if prediction[0] == 1:
    print("Prediction: Spam")
else:
    print("Prediction: Ham (Not Spam)")