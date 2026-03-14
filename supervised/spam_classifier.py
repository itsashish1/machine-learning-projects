from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Sample email dataset (ham=0, spam=1)
emails = [
    ('Win a free iPhone now! Click here', 1),
    ('Meeting scheduled for tomorrow at 10am', 0),
    ('Congratulations! You won Rs.50 lakh lottery', 1),
    ('Please review the attached assignment', 0),
    ('URGENT: Claim your prize money now', 1),
    ('Can we reschedule the lab submission?', 0),
    ('Get rich quick - work from home', 1),
    ('Faculty meeting notes attached', 0),
    ('Free gift cards available, act now!', 1),
    ('Tomorrow is the last date for form submission', 0),
    ('Earn money daily without any effort', 1),
    ('Library books due date extended', 0),
]

texts, labels = zip(*emails)
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.3, random_state=42)

vec = CountVectorizer()
X_train_v = vec.fit_transform(X_train)
X_test_v = vec.transform(X_test)

model = MultinomialNB()
model.fit(X_train_v, y_train)
preds = model.predict(X_test_v)

print(f'Accuracy: {accuracy_score(y_test, preds):.4f}')
print(classification_report(y_test, preds, target_names=['Ham', 'Spam']))
