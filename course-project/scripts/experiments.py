"""K-means clustering and domain classification runs."""

from hashlib import sha256

import numpy as np
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
                             normalized_mutual_info_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from common import DUMMY, KMEANS, KNN, TREE
from features import classification_features


def label_agreement(clusters, labels):
    return {"ari": float(adjusted_rand_score(labels, clusters)),
            "nmi": float(normalized_mutual_info_score(labels, clusters, average_method="arithmetic"))}


def run_kmeans(matrix, k, seed, domains, intents):
    """Fit one K-means; labels are used only after fitting, for external evaluation."""
    model = KMeans(n_clusters=k, random_state=seed, **KMEANS).fit(matrix)
    rows = [{"k": k, "seed": seed, "label": name, **label_agreement(model.labels_, labels),
             "inertia": float(model.inertia_), "iterations": int(model.n_iter_)}
            for name, labels in (("domain", domains), ("intent", intents))]
    return model.labels_, rows


def vocabulary_digest(vectorizer):
    terms = sorted(vectorizer.vocabulary_)
    idf = vectorizer.idf_[[vectorizer.vocabulary_[term] for term in terms]]
    return sha256(("\n".join(terms) + "\n" + ",".join(f"{v:.17g}" for v in idf)).encode()).hexdigest()


def scores(y_true, y_pred, domains):
    recall = recall_score(y_true, y_pred, labels=domains, average=None, zero_division=0)
    return ({"accuracy": float(accuracy_score(y_true, y_pred)),
             "macro_f1": float(f1_score(y_true, y_pred, labels=domains, average="macro",
                                        zero_division=0))},
            dict(zip(domains, map(float, recall))),
            confusion_matrix(y_true, y_pred, labels=domains))


def vote(neighbor_labels, classes):
    """Majority vote of each row's neighbors; ties go to the first class in ``classes``."""
    codes = np.searchsorted(classes, neighbor_labels)
    counts = np.apply_along_axis(np.bincount, 1, codes, minlength=len(classes))
    return classes[counts.argmax(axis=1)]


def run_classification(frame, part, seed, domains, minilm=None):
    """Run every classifier on one split; return predictions, neighbors, and fitted models."""
    train, test = frame[part == "train"], frame[part == "test"]
    y_train, y_test = train["domain"].to_numpy(), test["domain"].to_numpy()
    minilm_train = minilm[part.to_numpy() == "train"] if minilm is not None else None
    minilm_test = minilm[part.to_numpy() == "test"] if minilm is not None else None
    features, vectorizer, info = classification_features(train["text"].tolist(),
                                                         test["text"].tolist(),
                                                         minilm_train, minilm_test)
    info["vocabulary_sha256"] = vocabulary_digest(vectorizer)

    dummy = DummyClassifier(random_state=seed, **DUMMY).fit(np.zeros((len(train), 1)), y_train)
    predictions = {"dummy": dummy.predict(np.zeros((len(test), 1)))}
    neighbors, vote_mismatches, models = {}, {}, {"vectorizer": vectorizer}
    for name, (x_train, x_test) in features.items():
        knn = KNeighborsClassifier(**KNN).fit(x_train, y_train)
        predictions[f"{name}_knn"] = knn.predict(x_test)
        distances, indices = knn.kneighbors(x_test)
        voted = vote(y_train[indices], knn.classes_)
        vote_mismatches[name] = int((voted != predictions[f"{name}_knn"]).sum())
        neighbors[name] = (distances, indices)
        tree = DecisionTreeClassifier(random_state=seed, **TREE).fit(x_train, y_train)
        predictions[f"{name}_tree"] = tree.predict(x_test)
        models[f"{name}_tree"] = tree
    info["knn_vote_mismatches"] = vote_mismatches
    return {"train": train, "test": test, "predictions": predictions, "neighbors": neighbors,
            "models": models, "info": info}


def tree_top_nodes(tree, feature_names, max_depth=2):
    """Describe split nodes at depth 0..max_depth with class counts at the node and children."""
    structure = tree.tree_
    classes = tree.classes_
    depth = {0: 0}
    rows = []

    def counts(node):
        values = structure.value[node, 0] * structure.weighted_n_node_samples[node]
        return {str(classes[i]): int(round(v)) for i, v in enumerate(values) if round(v) > 0}

    def top(node, n=3):
        return "; ".join(f"{name}={count}" for name, count in
                         sorted(counts(node).items(), key=lambda item: (-item[1], item[0]))[:n])

    for node in range(structure.node_count):
        left, right = structure.children_left[node], structure.children_right[node]
        if left == -1:
            continue
        depth[left] = depth[right] = depth[node] + 1
        if depth[node] > max_depth:
            continue
        rows.append({"node": node, "depth": depth[node],
                     "feature": str(feature_names[structure.feature[node]]),
                     "threshold": float(structure.threshold[node]),
                     "samples": int(structure.n_node_samples[node]),
                     "node_top_domains": top(node),
                     "left_child": int(left), "left_rule": "weight <= threshold",
                     "left_samples": int(structure.n_node_samples[left]),
                     "left_top_domains": top(left),
                     "right_child": int(right), "right_rule": "weight > threshold",
                     "right_samples": int(structure.n_node_samples[right]),
                     "right_top_domains": top(right)})
    return rows
