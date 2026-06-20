import json
import pickle

import pandas
import seaborn
import matplotlib.pyplot as mplot
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# conversion to ekman
def load_emotions():
    with open('emotions.txt') as f:
        return [line.strip() for line in f]


def load_ekman_mapping():
    with open('ekman_mapping.json') as f:
        mapping = json.load(f)
    mapping['neutral'] = ['neutral']
    original_to_ekman = {}
    for ekman, originals in mapping.items():
        for original in originals:
            original_to_ekman[original] = ekman
    return original_to_ekman


def convert_file(emotions, original_to_ekman, file_name):
    with open(file_name) as fin, open('converted/' + file_name, 'w') as fout:
        for line in fin:
            text, label_ids, _comment_id = line.rstrip('\n').split('\t')
            if ',' in label_ids:
                continue
            ekman_emotion = original_to_ekman[emotions[int(label_ids)]]
            fout.write(f'{text}\t{ekman_emotion}\n')


def load_converted(file_name):
    texts, labels = [], []
    with open('converted/' + file_name) as f:
        for line in f:
            text, label = line.rstrip('\n').split('\t')
            texts.append(text)
            labels.append(label)
    return texts, labels

# Source: NaiveBayes.ipynb
def train_naive_bayes(train_df):
    pipeline = Pipeline([
        ('vec', CountVectorizer()),
        ('clf', MultinomialNB()),
    ])

    param_grid = {
        'vec__max_features': [16000, 32000],
        'vec__ngram_range': [(1, 1), (1, 2)],
        'vec__lowercase': [True],
        'clf__alpha': [0.1, 1.0],
    }

    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid.fit(train_df['text'], train_df['label'])

    for score, params in zip(grid.cv_results_['mean_test_score'], grid.cv_results_['params']):
        print(score, params)

    print('\nBest parameters:', grid.best_params_)
    print('\nBest accuracy:', grid.best_score_)

    return grid.best_estimator_


def evaluate(model, test_df):
    gold = test_df['label']
    silver = model.predict(test_df['text'])

    print('\nTest accuracy:', accuracy_score(gold, silver))

    print(classification_report(gold, silver))

    labels = sorted(gold.unique())
    matrix = confusion_matrix(gold, silver, labels=labels)
    seaborn.heatmap(matrix, xticklabels=labels, yticklabels=labels, annot=True, fmt='d')
    mplot.xticks(rotation=90)
    mplot.savefig('confusion_matrix.png')


def save_model(model, file_name='nb_classifier.pickle'):
    with open(file_name, 'wb') as dmp:
        pickle.dump(model, dmp)

def main():
    emotions = load_emotions()
    original_to_ekman = load_ekman_mapping()

    convert_file(emotions, original_to_ekman, 'train.tsv')
    convert_file(emotions, original_to_ekman, 'dev.tsv')
    convert_file(emotions, original_to_ekman, 'test.tsv')

    train_texts, train_labels = load_converted('train.tsv')
    dev_texts, dev_labels = load_converted('dev.tsv')
    test_texts, test_labels = load_converted('test.tsv')

    train_df = pandas.DataFrame({'text': train_texts + dev_texts, 'label': train_labels + dev_labels})
    test_df = pandas.DataFrame({'text': test_texts, 'label': test_labels})

    best_model = train_naive_bayes(train_df)
    evaluate(best_model, test_df)
    save_model(best_model)


if __name__ == '__main__':
    main()
