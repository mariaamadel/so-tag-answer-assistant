# Stack Overflow Tag & Answer Assistant

NLP (AI407) final project, team 101. A public Streamlit front end onto the same system as
`notebooks/05_demo.ipynb`: paste a Stack Overflow question and it returns

1. the top five tags with their scores, from the best tag classifier of notebook 03,
2. the three most similar existing questions, from the inverted-index retriever,
3. the best-scored answer of the closest question.

Nothing is trained here and nothing is simulated. Every artifact in `artifacts/` is the saved
output of notebooks 02 and 03, and the cleaning, scoring and retrieval code is the notebook's
own code, unchanged.

## Layout

    streamlit_app.py            the Streamlit interface
    requirements.txt
    artifacts/                  tag_vocab.json, best_model.json, best_tagger.joblib,
                                tfidf_vectorizer.joblib, tfidf_train.npz.part00/.part01
    data_processed/             questions.parquet, best_answer.parquet, examples.json

In the repository these data files sit at the top level instead of in the two folders,
because GitHub's web uploader keeps file names but not folder paths. The app looks in
`artifacts/` and `data_processed/` first and falls back to its own directory, so both
layouts work unchanged.

`tfidf_train.npz` is the 57,442 x 50,000 retrieval index, saved as two chunks because
GitHub's web uploader caps a single file at 25 MiB. `streamlit_app.py` joins them in memory at
startup; if the whole `tfidf_train.npz` is present it is used instead.

## What was trimmed, and what was not

The demo reads four columns from the 220 MB artifact set: the question id, its title, its
twenty tag scores, and the answer text. The full `questions.parquet` and `best_answer.parquet`
also carry tokenised text, code blocks and statistics that only notebooks 01-04 use, so those
columns are not shipped here. Every row is kept, in the original order, and the index is
byte-for-byte the same matrix (the retriever casts it to float32 on load, so storing it as
float32 changes nothing).

Checked against the notebook's own recorded output: the test-split question "ASP.Net 2.0
Application without Business Logic Layer?" returns asp.net 0.982, .net 0.221, c# 0.095,
sql 0.063, objective-c 0.011, and the same top match at similarity 0.273, exactly as
notebook 05 printed.

## Run locally

    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Credits

Dataset: Stack Overflow, StackSample (Kaggle), CC-BY-SA 3.0. Classifiers and vectoriser:
scikit-learn. No pretrained language model, no transformer, no external AI API.
