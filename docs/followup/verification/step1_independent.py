"""Independent Step 1 audit. Published data rows are read only after checkpointing."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import tempfile
import time
from collections import Counter
from pathlib import Path

for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

METRICS = ('pairwise', 'nearest_neighbor', 'vendi', 'q2', 'qinf')
FIELDS = METRICS + ('lambda_max', 'mean_norm2')
RATES = (10, 30, 50)
VERSIONS = ('uniform', '3', '1')
BASE = (0, 'clean')
CASES = (BASE,) + tuple((r, v) for r in RATES for v in VERSIONS)
SCORE_KEY = ('representation', 'kind', 't', 'sample_size', 'base_id', 'rate', 'variant')
GROUP = ('sample_size', 'rate', 'variant', 'representation', 'kind')
KEYS = {
    'scores': SCORE_KEY,
    'p1': GROUP + ('metric',),
    'p1_pooled': ('variant', 'representation', 'kind', 'metric'),
    'p2': GROUP + ('metric',),
    'e4': GROUP,
}
EXACT = {'count', 'decreased', 'tied', 'increased', 'identical_to_uniform',
         'zero_difference_pairs', 'compared', 'higher', 'lower',
         'increased_pairwise', 'increased_qinf', 'increased_both'}
ATOL, RTOL = 1e-10, 1e-8
NAN = float('nan')


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def manifests(corpus, samples):
    bases = jsonlines(samples / 'bases.jsonl')
    variants = jsonlines(samples / 'variants.jsonl')
    lookup = {row['id']: index for index, row in enumerate(corpus)}
    assert len(lookup) == len(corpus) == 22491
    assert len({row['text'] for row in corpus}) == len(corpus)
    assert len(bases) == 200 and len(variants) == 600
    prepared = []
    position_checks = permutation_checks = 0
    for t, base in enumerate(bases):
        n = 300 if t < 100 else 600
        b = n // 10
        assert (base['t'], base['sample_size'], base['base_id'], base['seed'],
                base['condition']) == (t, n, t % 100, 200000 + t, [10, 1, b])
        rows = base['samples']
        indices = [lookup[row['id']] for row in rows]
        assert len(indices) == len(set(indices)) == n
        assert len({row['domain'] for row in rows}) == 10
        assert len({row['intent'] for row in rows}) == 10
        assert set(Counter(row['intent'] for row in rows).values()) == {b}
        for row, index in zip(rows, indices):
            assert all(row[label] == corpus[index][label] for label in ('intent', 'domain'))
        identity = np.arange(n)
        counts = [np.ones(n, dtype=int)]
        for j, rate in enumerate(RATES):
            entry = variants[3 * t + j]
            seed = 210000 + 3 * t + j
            m = b * rate // 100
            assert tuple(entry[key] for key in ('t', 'sample_size', 'base_id', 'rate',
                         'rate_index', 'seed', 'replaced_per_intent')) == (
                             t, n, t % 100, rate, j, seed, m)
            rng = np.random.default_rng(seed)
            permutations = [rng.permutation(b) for _ in range(10)]
            assert [p.tolist() for p in permutations] == entry['permutations']
            permutation_checks += n
            sources = {version: identity.copy() for version in VERSIONS}
            for block, permutation in enumerate(permutations):
                start = block * b
                assert len({(row['intent'], row['domain'])
                            for row in rows[start:start + b]}) == 1
                targets = start + permutation[:m]
                for version, width in zip(VERSIONS, (m, 3, 1)):
                    sources[version][targets] = start + permutation[m + np.arange(m) % width]
            identical = []
            for version, source in sources.items():
                assert source.tolist() == entry['sources'][version]
                position_checks += n
                assert np.array_equal(source // b, identity // b)
                changed = source != identity
                weights = np.bincount(source, minlength=n)
                assert np.array_equal(changed, sources['uniform'] != identity)
                assert np.array_equal(weights == 0, changed)
                assert np.all(changed.reshape(10, b).sum(axis=1) == m)
                if version != 'uniform' and np.array_equal(source, sources['uniform']):
                    identical.append(version)
                counts.append(weights)
            assert identical == entry['identical_to_uniform'] == (
                ['3'] if n == 300 and rate == 10 else [])
        prepared.append((indices, counts))
    print(f'Manifests: 200 bases, 600 replacement groups, {permutation_checks} permutation '
          f'positions and {position_checks} source positions exact; all invariants passed.')
    return prepared, lookup


def scores(gram, weights):
    n = len(weights)
    assert np.max(np.abs(gram - gram.T)) <= ATOL
    assert np.max(np.abs(gram.diagonal() - 1)) <= ATOL
    keep = weights > 0
    w = weights[keep]
    kernel = gram[np.ix_(keep, keep)]
    distances = 1 - np.clip(kernel, -1, 1)
    np.fill_diagonal(distances, 0)
    pairwise = w @ distances @ w / (n * (n - 1))
    np.fill_diagonal(distances, np.inf)
    nearest = np.where(w > 1, 0, distances.min(axis=1)) @ w / n
    # The omitted eigenvalues are zero. The compressed kernel is the restriction
    # to vectors constant within each duplicate group, in an orthonormal basis.
    scale = np.sqrt(w / n)
    eigenvalues = eigvalsh(kernel * scale[:, None] * scale, check_finite=False)
    assert eigenvalues[0] >= -ATOL
    positive = eigenvalues[eigenvalues > 0]
    p = positive / positive.sum()
    return (pairwise, nearest, np.exp(-p @ np.log(p)), 1 / (p @ p), 1 / p[-1],
            eigenvalues[-1], w @ kernel @ w / n**2)


def compute(corpus, cache, prepared, lookup, settings):
    result = {}
    for representation in settings['representations']:
        if representation == 'tfidf':
            config = dict(settings['tfidf'])
            config['ngram_range'] = tuple(config['ngram_range'])
            matrix = TfidfVectorizer(**config).fit_transform(row['text'] for row in corpus)
            assert np.allclose(np.asarray(matrix.multiply(matrix).sum(axis=1)), 1,
                               atol=ATOL, rtol=0)
            mean = np.asarray(matrix.mean(axis=0)).ravel()
        else:
            directory = cache / settings['cache_keys'][representation]
            ids = json.loads((directory / 'row_ids.json').read_text())
            order = {i: j for j, i in enumerate(ids)}
            assert len(ids) == len(order) and order.keys() == lookup.keys()
            matrix = np.load(directory / 'vectors.npy', mmap_mode='r')
            assert matrix.dtype == np.float64 and matrix.shape[0] == len(ids)
            assert np.allclose(np.einsum('ij,ij->i', matrix, matrix), 1, atol=ATOL, rtol=0)
            mean = matrix.mean(axis=0)
        mean_products = matrix @ mean
        mean_squared = mean @ mean
        for t, (indices, weights) in enumerate(prepared):
            if representation != 'tfidf':
                indices = [order[corpus[index]['id']] for index in indices]
            rows = matrix[indices]
            products = rows @ rows.T
            gram = products.toarray() if representation == 'tfidf' else products
            projection = mean_products[indices]
            centered = gram - projection[:, None] - projection + mean_squared
            norm = np.sqrt(centered.diagonal())
            assert np.all(np.isfinite(norm) & (norm > 0))
            centered = centered / norm[:, None] / norm
            n = len(indices)
            for kind, kernel in (('raw', gram), ('centered', centered)):
                for (rate, version), weight in zip(CASES, weights):
                    key = (representation, kind, t, n, t % 100, rate, version)
                    result[key] = dict(zip(FIELDS, scores(kernel, weight)))
        print(f'Scored {representation}: 4,000 rows', flush=True)
    return result


def direction(delta, reference):
    return np.where(np.abs(delta) <= ATOL + RTOL * np.abs(reference), 0, np.sign(delta))


def summarize(score_rows):
    output = {table: {} for table in ('p1', 'p1_pooled', 'p2', 'e4')}
    directions = {}
    draws = [np.random.default_rng(280000 + i).integers(0, 100, (10000, layers, 100))
             for i, layers in enumerate((1, 1, 2))]

    def estimate(row, name, values, draw):
        values = np.atleast_2d(values)
        if np.all(np.isfinite(values)):
            simulations = values[np.arange(len(values))[None, :, None], draw].mean(axis=(1, 2))
            low, high = np.percentile(simulations, (2.5, 97.5), method='linear')
            row.update({name: values.mean(), name + '_low': low, name + '_high': high})
        else:
            row.update({name: NAN, name + '_low': NAN, name + '_high': NAN})

    def p1(sign, drop, relative, draw, pooled=False):
        row = dict(count=sign.size, decreased=np.count_nonzero(sign == -1),
                   tied=np.count_nonzero(sign == 0), increased=np.count_nonzero(sign == 1))
        for name, values in (('increased_rate', sign == 1), ('mean_drop', drop),
                             ('mean_relative_change', relative)):
            if pooled:
                values = values.mean(axis=1)
            estimate(row, name, values, draw)
            row[name + '_reason'] = '' if np.isfinite(row[name]) else 'zero clean score'
        return row

    for representation, kind in sorted({key[:2] for key in score_rows}):
        def column(n, rate, version, field):
            return np.array([score_rows[representation, kind, i + (100 if n == 600 else 0),
                                        n, i, rate, version][field] for i in range(100)])

        pooled = {metric: [[], [], []] for metric in METRICS}
        for size_index, n in enumerate((300, 600)):
            draw = draws[size_index]
            clean_ratio = column(n, *BASE, 'mean_norm2') / column(n, *BASE, 'lambda_max')
            for rate in RATES:
                for version in VERSIONS:
                    group = (n, rate, version, representation, kind)
                    same = n == 300 and rate == 10 and version == '3'
                    changes = {}
                    for metric in METRICS:
                        key = group + (metric,)
                        clean = column(n, *BASE, metric)
                        dirty = column(n, rate, version, metric)
                        delta = dirty - clean
                        sign = direction(delta, clean)
                        relative = np.divide(dirty, clean, out=np.full_like(clean, NAN),
                                             where=clean != 0) - 1
                        changes[metric] = (sign == 1, relative)
                        directions['p1', key] = (sign, delta, clean)
                        row = p1(sign, -delta, relative, draw)
                        row['identical_to_uniform'] = 100 if same else 0
                        output['p1'][key] = row
                        if version == 'uniform':
                            for entries, values in zip(pooled[metric], (sign, -delta, relative)):
                                entries.append(values)
                            continue
                        uniform = column(n, rate, 'uniform', metric)
                        diff = dirty - uniform
                        diff_sign = direction(diff, uniform)
                        directions['p2', key] = (diff_sign, diff, uniform)
                        if same:
                            assert not np.any(diff)
                        row = dict(zero_difference_pairs=100 if same else 0, compared=not same,
                                   reason='identical to uniform' if same else '',
                                   count=0 if same else 100,
                                   higher=0 if same else np.count_nonzero(diff_sign == 1),
                                   tied=0 if same else np.count_nonzero(diff_sign == 0),
                                   lower=0 if same else np.count_nonzero(diff_sign == -1))
                        for name, values in (('higher_rate', diff_sign == 1),
                                             ('mean_difference', diff)):
                            estimate(row, name, np.full(100, NAN) if same else values, draw)
                        output['p2'][key] = row
                    up_a, rel_a = changes['pairwise']
                    up_b, rel_b = changes['qinf']
                    a, b = up_a.mean(), up_b.mean()
                    chance = a * b + (1 - a) * (1 - b)
                    row = dict(count=100, increased_pairwise=up_a.sum(), increased_qinf=up_b.sum(),
                               increased_both=(up_a & up_b).sum(), chance=chance,
                               ratio_median_clean=np.median(clean_ratio),
                               ratio_median_dirty=np.median(column(n, rate, version, 'mean_norm2') /
                                                           column(n, rate, version, 'lambda_max')))
                    estimate(row, 'agreement', up_a == up_b, draw)
                    row['kappa'] = (row['agreement'] - chance) / (1 - chance) if chance != 1 else NAN
                    valid = all(np.isfinite(x).all() and np.ptp(x) > 0 for x in (rel_a, rel_b))
                    row['spearman_rho'] = spearmanr(rel_a, rel_b).statistic if valid else NAN
                    row['kappa_reason'] = '' if chance != 1 else 'chance agreement is one'
                    row['spearman_reason'] = '' if valid else 'undefined or constant relative change'
                    output['e4'][group] = row
        for metric, entries in pooled.items():
            values = [np.asarray(x).reshape(2, 3, 100) for x in entries]
            output['p1_pooled']['uniform', representation, kind, metric] = p1(
                *values, draws[2], pooled=True)
    return output, directions


def read_csv(directory, table):
    def identity(field, value):
        return int(value) if field in {'t', 'sample_size', 'base_id', 'rate'} else value

    rows = {}
    with (directory / (table + '.csv')).open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(identity(field, row.pop(field)) for field in KEYS[table])
            assert key not in rows
            rows[key] = row
    return rows


def number(value):
    if value == '':
        return NAN
    if isinstance(value, str) and value.lower() in ('true', 'false'):
        return float(value.lower() == 'true')
    return float(value)


def compare(title, actual, published):
    common = sorted(actual.keys() & published.keys())
    print(f'{title}: keys compared={len(common)} missing={len(published.keys() - actual.keys())} '
          f'extra={len(actual.keys() - published.keys())}')
    if len(common) != len(actual) or len(common) != len(published):
        print('  First missing/extra keys:',
              sorted(published.keys() - actual.keys())[:3],
              sorted(actual.keys() - published.keys())[:3])
    if not common:
        return
    assert actual[common[0]].keys() == published[common[0]].keys()
    for field in published[common[0]]:
        if field.endswith('reason'):
            differences = Counter((actual[k][field], published[k][field]) for k in common
                                  if actual[k][field] != published[k][field])
            print(f'  {field}: n={len(common)} exact_text_mismatches={sum(differences.values())} '
                  f'wording_pairs={dict(differences)}')
            continue
        left = np.array([number(actual[k][field]) for k in common])
        right = np.array([number(published[k][field]) for k in common])
        finite = np.isfinite(left) & np.isfinite(right)
        abs_diff = np.abs(left[finite] - right[finite])
        denominator = np.abs(right[finite])
        bound = 0 if field in EXACT else ATOL + RTOL * denominator
        failures = abs_diff > bound
        undefined = ~(finite | (np.isnan(left) & np.isnan(right)))
        relative = np.divide(abs_diff, denominator,
                             out=np.where(abs_diff == 0, 0., np.inf), where=denominator != 0)
        failure_keys = [k for k, bad in zip(common, undefined) if bad]
        failure_keys.extend(k for k, bad in zip(np.asarray(common, dtype=object)[finite], failures)
                            if bad)
        print(f'  {field}: n={len(common)} finite={finite.sum()} '
              f'outside={failures.sum() + undefined.sum()} '
              f'max_abs={abs_diff.max(initial=0):.17g} max_rel={relative.max(initial=0):.17g}')
        if failure_keys:
            print('    First failing keys:', [tuple(k) for k in failure_keys[:5]])


def compare_directions(own, submitted):
    for test in ('p1', 'p2'):
        changed_groups = changed_pairs = pair_count = 0
        for key, (sign, delta, ref) in own.items():
            if key[0] != test:
                continue
            pair_count += len(sign)
            difference = sign != submitted[key][0]
            changed_groups += difference.any()
            changed_pairs += difference.sum()
            if difference.any():
                print('  Direction mismatch:', key, 'base_ids=', np.flatnonzero(difference).tolist())
        print(f'{test} directions: {pair_count} pairs, {changed_pairs} different pairs in '
              f'{changed_groups} groups')
        for label, source in (('independent', own), ('published scores', submitted)):
            ratios = np.concatenate([
                np.abs(delta) / (ATOL + RTOL * np.abs(ref))
                for key, (_, delta, ref) in source.items() if key[0] == test
            ])
            nonzero = ratios[ratios > 0]
            print(f'  {label}: exact_zero={np.count_nonzero(ratios == 0)}, '
                  f'nonzero_below_100x={np.count_nonzero((ratios > 0) & (ratios < 100))}, '
                  f'0.99x_to_1.01x={np.count_nonzero(np.abs(ratios - 1) <= .01)}, '
                  f'closest_nonzero_to_1x={nonzero[np.argmin(np.abs(nonzero - 1))]:.17g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--step1', type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    sha = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    assert sha == '5e5ddc10a7c706256a257ba068f8cf62038f04e01b620f8a454f57fd405a0f37'
    print('Corpus SHA-256:', sha)
    corpus = jsonlines(args.corpus)
    directory = args.step1 / 'results'
    settings = json.loads((directory / 'run.json').read_text())['settings']
    prepared, lookup = manifests(corpus, args.step1 / 'samples')
    own = compute(corpus, args.cache, prepared, lookup, settings)
    tables, directions = summarize(own)
    with tempfile.TemporaryFile() as checkpoint:
        pickle.dump((prepared, own, tables, directions), checkpoint)
        checkpoint.flush()
        os.fsync(checkpoint.fileno())
        print(f'Independent calculations checkpointed at {time.monotonic() - start:.2f} s.',
              flush=True)
        published = read_csv(directory, 'scores')
        compare('scores', own, published)
        from_published = {key: {field: float(value) for field, value in row.items()}
                          for key, row in published.items()}
        published_tables, published_directions = summarize(from_published)
        compare_directions(directions, published_directions)
        for table in tables:
            reference = read_csv(directory, table)
            compare('independent scores -> ' + table, tables[table], reference)
            compare('published scores -> ' + table, published_tables[table], reference)
    print(f'Wall time: {time.monotonic() - start:.2f} s.')


if __name__ == '__main__':
    main()
