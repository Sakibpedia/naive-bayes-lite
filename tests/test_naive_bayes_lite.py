from naive_bayes_lite.naive_bayes_lite import fit, predict


def test_spam_ham_classification():
    docs = ["buy cheap now win prize", "cheap pills buy now", "meeting notes attached", "project plan review"]
    labels = ["spam", "spam", "ham", "ham"]
    model = fit(docs, labels)
    assert predict("win cheap prize", model) == "spam"
    assert predict("review meeting notes", model) == "ham"
