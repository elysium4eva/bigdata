"""Lecture 10 / Task A: PMI, shifted PPMI, truncated SVD and SGNS on the CS224N corpus."""  # module docstring
import os  # filesystem paths
import time  # runtime measurement
import collections  # token and co-occurrence counting
import unicodedata  # text normalisation
import numpy as np  # arrays and linear algebra
import matplotlib  # plotting backend switch
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt  # figure creation
from matplotlib import gridspec  # panel layout
from scipy import sparse, stats  # sparse matrices and rank correlations
from scipy.sparse.linalg import svds  # truncated SVD
from scipy.special import expit  # numerically stable sigmoid

ROOT = r"D:\google\teaching\big data analytics\lecture notes 2026"  # project root
CORPUS = os.path.join(ROOT, "website", "data", "lecture10", "l10_corpus.txt")  # input corpus
FIG_DIR = os.path.join(ROOT, "website", "figures", "lecture10")  # figure folder
DATA_DIR = os.path.join(ROOT, "website", "data", "lecture10")  # data folder
COPY_DIR = os.path.join(ROOT, "lecture10-2026-szu", "figures")  # mirror figure folder
FIG_PATH = os.path.join(FIG_DIR, "fig_pmi_sgns.png")  # output figure
CSV_PATH = os.path.join(DATA_DIR, "l10_pmi_sgns.csv")  # output table

VOCAB_SIZE = 3000  # vocabulary cut-off
DIM = 100  # embedding / SVD dimension
WINDOW = 5  # symmetric context window
SHIFT = 5.0  # negative-sampling shift k
SGNS_K = 5  # negatives per positive pair
SGNS_EPOCHS = 6  # passes over the training pairs
BATCH = 1024  # SGNS mini-batch size
LR = 0.2  # AdaGrad base learning rate
SEED = 42  # global reproducibility seed
HOLDOUT = 0.10  # fraction of pair types kept out of SGNS training

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]  # font stack
plt.rcParams["axes.unicode_minus"] = False  # normal minus signs
plt.rcParams["savefig.dpi"] = 200  # raster resolution


def load_tokens():  # read and normalise the corpus
    """Read the tokenised corpus and return its whitespace tokens."""  # docstring
    with open(CORPUS, "r", encoding="utf-8") as fh:  # open the corpus file
        text = fh.read()  # whole corpus as one string
    text = unicodedata.normalize("NFKC", text)  # normalise unicode forms
    return text.split()  # whitespace tokenisation


def build_vocab(tokens):  # top-N vocabulary
    """Return vocabulary list, word-to-id map, id stream and counts."""  # docstring
    counts = collections.Counter(tokens)  # raw token frequencies
    vocab = [w for w, _ in counts.most_common(VOCAB_SIZE)]  # keep the most frequent words
    word2id = {w: i for i, w in enumerate(vocab)}  # word lookup table
    ids = np.array([word2id.get(t, -1) for t in tokens], dtype=np.int64)  # -1 marks OOV
    freq = np.array([counts[w] for w in vocab], dtype=np.float64)  # in-vocabulary counts
    return vocab, word2id, ids, freq  # bundle the results


def build_cooc(ids, n_vocab):  # weighted and integer co-occurrence matrices
    """Count window pairs with 1/d weighting and also keep integer counts."""  # docstring
    weighted = collections.defaultdict(float)  # 1/d weighted counts
    integer = collections.defaultdict(int)  # unweighted counts
    for i, a in enumerate(ids):  # walk over every centre token
        if a < 0:  # skip out-of-vocabulary centres
            continue  # next position
        for d in range(1, WINDOW + 1):  # distances 1..5
            j = i + d  # right-hand neighbour
            if j >= len(ids):  # stop at the end of the corpus
                break  # no more distances
            b = ids[j]  # neighbour id
            if b < 0:  # skip out-of-vocabulary neighbours
                continue  # next distance
            weighted[(a, b)] += 1.0 / d  # right-hand weighted count
            weighted[(b, a)] += 1.0 / d  # symmetric left-hand count
            integer[(a, b)] += 1  # right-hand integer count
            integer[(b, a)] += 1  # symmetric integer count
    keys = np.array(list(weighted.keys()), dtype=np.int64)  # stack the pair keys
    vals = np.array(list(weighted.values()), dtype=np.float64)  # stack the weights
    ints = np.array([integer[(int(a), int(b))] for a, b in keys], dtype=np.int64)  # integer counts
    mat = sparse.coo_matrix((vals, (keys[:, 0], keys[:, 1])), shape=(n_vocab, n_vocab))  # weighted co-occurrence
    return mat.tocsr(), keys, vals, ints  # canonical CSR form


def pmi_tables(mat):  # PMI and shifted PPMI
    """Return PMI values, the PPMI matrix for k=1 and the SPPMI matrix for k=5."""  # docstring
    row = np.asarray(mat.sum(axis=1)).ravel()  # context marginals (rows)
    col = np.asarray(mat.sum(axis=0)).ravel()  # context marginals (columns)
    total = float(mat.sum())  # total weighted mass
    coo = mat.tocoo()  # COO view for aligned data/indices
    pmi = np.log(coo.data * total / (row[coo.row] * col[coo.col]))  # log of the association ratio
    base = sparse.coo_matrix((pmi, (coo.row, coo.col)), shape=mat.shape).tocsr()  # PMI matrix
    ppmi = base.copy()  # copy before clipping
    ppmi.data = np.maximum(ppmi.data - np.log(1.0), 0.0)  # shift by log 1 and clip
    ppmi.eliminate_zeros()  # drop zeros for an honest sparsity count
    sppmi = base.copy()  # copy before shifting
    sppmi.data = np.maximum(sppmi.data - np.log(SHIFT), 0.0)  # shift by log 5 and clip
    sppmi.eliminate_zeros()  # drop zeros for an honest sparsity count
    return base, ppmi, sppmi  # PMI matrix plus the two clipped variants


def train_sgns(keys, freq, held_mask):  # skip-gram with negative sampling
    """Train SGNS in numpy: u_w dot v_c, K negatives, AdaGrad updates."""  # docstring
    rng = np.random.default_rng(0)  # dedicated training generator
    n_vocab = len(freq)  # vocabulary size
    p_neg = freq ** 0.75  # smoothed unigram distribution
    p_neg = p_neg / p_neg.sum()  # normalise to a probability vector
    train1 = keys[~held_mask]  # pair types used for training
    train = np.vstack([train1, train1[:, ::-1]])  # both directions as centre-context
    u = (rng.random((n_vocab, DIM)) - 0.5) / DIM  # input vectors, small random init
    v = (rng.random((n_vocab, DIM)) - 0.5) / DIM  # output vectors, small random init
    au = np.ones((n_vocab, DIM))  # AdaGrad accumulator for u
    av = np.ones((n_vocab, DIM))  # AdaGrad accumulator for v
    history = []  # epoch losses
    start = time.time()  # timer for the training loop
    for epoch in range(SGNS_EPOCHS):  # repeat over the corpus
        order = rng.permutation(len(train))  # shuffle pairs every epoch
        running = 0.0  # summed batch loss
        batches = 0  # number of batches
        for s in range(0, len(train) - BATCH + 1, BATCH):  # mini-batches
            batch = train[order[s:s + BATCH]]  # current batch of pairs
            c = batch[:, 0]  # centre ids
            w = batch[:, 1]  # context ids
            uc = u[c]  # centre vectors
            vw = v[w]  # context vectors
            pos = np.einsum("bd,bd->b", uc, vw)  # positive scores
            neg = rng.choice(n_vocab, size=(BATCH, SGNS_K), p=p_neg)  # negative samples
            negs = np.einsum("bd,bkd->bk", uc, v[neg])  # negative scores
            gp = expit(pos) - 1.0  # d loss / d positive score
            gn = expit(negs)  # d loss / d negative score
            g_u = gp[:, None] * vw + np.einsum("bk,bkd->bd", gn, v[neg])  # centre gradient
            g_v = gp[:, None] * uc  # positive context gradient
            g_n = gn[:, :, None] * uc[:, None, :]  # negative context gradients
            np.add.at(u, c, -LR * g_u / (np.sqrt(au[c]) + 1e-8))  # AdaGrad step for u
            np.add.at(au, c, g_u * g_u)  # accumulate squared gradients
            np.add.at(v, w, -LR * g_v / (np.sqrt(av[w]) + 1e-8))  # AdaGrad step for positive v
            np.add.at(av, w, g_v * g_v)  # accumulate squared gradients
            np.add.at(v, neg, -LR * g_n / (np.sqrt(av[neg]) + 1e-8))  # AdaGrad step for negative v
            np.add.at(av, neg, g_n * g_n)  # accumulate squared gradients
            pos_loss = -np.mean(np.log(expit(pos) + 1e-12))  # mean positive loss
            neg_loss = -np.mean(np.sum(np.log(expit(-negs) + 1e-12), axis=1))  # mean negative loss
            running += pos_loss + neg_loss  # accumulate batch loss
            batches += 1  # count the batch
        history.append(running / batches)  # store the epoch mean loss
    return u, v, train, history, time.time() - start  # trained factors


def cosine_neighbours(matrix, word2id, vocab, word, top=5):  # nearest neighbours by cosine
    """Return the top-cosine neighbours of a word, excluding the word itself."""  # docstring
    norm = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12  # row norms
    unit = matrix / norm  # unit-length rows
    idx = word2id[word]  # probe row
    sims = unit @ unit[idx]  # cosine to every vocabulary item
    order = np.argsort(-sims)  # descending similarity
    out = []  # neighbour list
    for j in order:  # scan the ranking
        if j == idx:  # skip the probe itself
            continue  # next candidate
        out.append((vocab[j], float(sims[j])))  # word and cosine
        if len(out) == top:  # stop when enough neighbours are collected
            break  # done
    return out  # ordered neighbours


def make_figure(ppmi, sppmi, x_eval, y_eval, rho_p, rho_s, slope, intercept, probes, nn_svd, nn_sgns):  # three-panel figure
    """Draw the PMI-vs-dot scatter, the sparsity bars and the neighbour table."""  # docstring
    fig = plt.figure(figsize=(15.0, 4.6))  # wide three-panel canvas
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 0.85, 1.25], wspace=0.32)  # panel widths
    ax0 = fig.add_subplot(gs[0, 0])  # scatter panel
    rng = np.random.default_rng(3)  # plotting subsample generator
    take = rng.choice(len(x_eval), size=min(3000, len(x_eval)), replace=False)  # visible points
    ax0.scatter(x_eval[take], y_eval[take], s=8, alpha=0.35, color="#2b6cb0", linewidths=0)  # held-out pairs
    grid = np.linspace(x_eval.min(), x_eval.max(), 50)  # line support
    ax0.plot(grid, slope * grid + intercept, color="#c53030", lw=1.8)  # fitted line
    ax0.set_xlabel("PMI(w, c) - log k")  # x axis label
    ax0.set_ylabel("u_w dot v_c")  # y axis label
    ax0.set_title("(a) SGNS dot product vs shifted PMI", fontsize=11)  # panel title
    ax0.grid(alpha=0.25, lw=0.6)  # light grid
    text = "Pearson r = %.3f\nSpearman rho = %.3f\nslope = %.3f, intercept = %.2f" % (rho_p, rho_s, slope, intercept)  # annotation
    ax0.text(0.03, 0.97, text, transform=ax0.transAxes, va="top", fontsize=9, bbox=dict(fc="white", ec="#cbd5e0", alpha=0.9))  # stats box
    ax1 = fig.add_subplot(gs[0, 1])  # sparsity panel
    labels = ["PPMI\n(k = 1)", "SPPMI\n(k = 5)"]  # bar labels
    values = [ppmi.nnz, sppmi.nnz]  # non-zero counts
    bars = ax1.bar(labels, values, color=["#4a5568", "#2f855a"], width=0.55)  # bars
    for bar, val in zip(bars, values):  # annotate each bar
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val * 1.01, "%d" % val, ha="center", va="bottom", fontsize=9)  # nnz label
    dens = "density %.4f vs %.4f" % (ppmi.nnz / ppmi.shape[0] ** 2, sppmi.nnz / sppmi.shape[0] ** 2)  # density text
    ax1.set_ylabel("non-zero entries")  # y axis label
    ax1.set_title("(b) Shifted PPMI sparsity", fontsize=11)  # panel title
    ax1.text(0.5, 0.02, dens, transform=ax1.transAxes, ha="center", fontsize=9)  # density note
    ax1.grid(alpha=0.25, axis="y", lw=0.6)  # light grid
    ax2 = fig.add_subplot(gs[0, 2])  # table panel
    ax2.axis("off")  # no axes for the table
    rows = []  # table rows
    for i in range(5):  # five neighbour ranks
        rows.append([nn_svd[probes[0]][i][0] + " %.2f" % nn_svd[probes[0]][i][1],  # SVD neighbour of probe 0
                     nn_sgns[probes[0]][i][0] + " %.2f" % nn_sgns[probes[0]][i][1],  # SGNS neighbour of probe 0
                     nn_svd[probes[1]][i][0] + " %.2f" % nn_svd[probes[1]][i][1],  # SVD neighbour of probe 1
                     nn_sgns[probes[1]][i][0] + " %.2f" % nn_sgns[probes[1]][i][1]])  # SGNS neighbour of probe 1
    cols = ["SVD: " + probes[0], "SGNS: " + probes[0], "SVD: " + probes[1], "SGNS: " + probes[1]]  # column headers
    table = ax2.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")  # render the table
    table.auto_set_font_size(False)  # fixed font size
    table.set_fontsize(8.5)  # readable small font
    table.scale(1.0, 1.55)  # row height
    for (row, col), cell in table.get_celld().items():  # style header cells
        if row == 0:  # header row only
            cell.set_facecolor("#edf2f7")  # light header background
    ax2.set_title("(c) Nearest neighbours by cosine", fontsize=11, pad=18)  # panel title
    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.14)  # explicit margins
    return fig  # finished figure


def main():  # driver
    """Run Task A end to end and write the figure plus the CSV."""  # docstring
    t_start = time.time()  # global timer
    os.makedirs(FIG_DIR, exist_ok=True)  # ensure the figure folder exists
    os.makedirs(DATA_DIR, exist_ok=True)  # ensure the data folder exists
    os.makedirs(COPY_DIR, exist_ok=True)  # ensure the mirror folder exists
    tokens = load_tokens()  # read the corpus
    vocab, word2id, ids, freq = build_vocab(tokens)  # build the vocabulary
    oov = int(np.sum(ids < 0))  # out-of-vocabulary token positions
    print("corpus tokens = %d | vocabulary = %d | OOV positions = %d" % (len(tokens), len(vocab), oov))  # corpus stats
    mat, keys, vals, ints = build_cooc(ids, len(vocab))  # co-occurrence matrices
    n_vocab = len(vocab)  # convenience alias
    print("co-occurrence nnz = %d | density = %.5f" % (mat.nnz, mat.nnz / n_vocab ** 2))  # matrix stats
    pmi_mat, ppmi, sppmi = pmi_tables(mat)  # PMI family
    print("PPMI nnz = %d | density = %.5f" % (ppmi.nnz, ppmi.nnz / n_vocab ** 2))  # PPMI stats
    print("SPPMI k=5 nnz = %d | density = %.5f" % (sppmi.nnz, sppmi.nnz / n_vocab ** 2))  # SPPMI stats
    u_svd, s_svd, _ = svds(ppmi, k=DIM)  # truncated SVD of PPMI
    order = np.argsort(-s_svd)  # descending singular values
    u_svd = u_svd[:, order]  # reorder left singular vectors
    s_svd = s_svd[order]  # reorder singular values
    w_svd = u_svd * np.sqrt(s_svd)  # spectral word vectors
    print("SVD k = %d | largest sigma = %.3f | smallest sigma = %.4f" % (DIM, s_svd[0], s_svd[-1]))  # SVD spectrum
    rng = np.random.default_rng(7)  # holdout generator
    perm = rng.permutation(len(keys))  # shuffle pair types
    n_held = int(HOLDOUT * len(keys))  # number of held-out types
    held = np.zeros(len(keys), dtype=bool)  # holdout mask
    held[perm[:n_held]] = True  # mark the held-out types
    u_sgns, v_sgns, train_pairs, history, train_time = train_sgns(keys, freq, held)  # train SGNS
    print("SGNS epochs = %d | training pairs = %d | held-out types = %d | final loss = %.4f | train time = %.1f s" % (SGNS_EPOCHS, len(train_pairs), n_held, history[-1], train_time))  # SGNS stats
    h_rows, h_cols = keys[held, 0], keys[held, 1]  # held-out pair arrays
    pmi_held = np.asarray(pmi_mat[h_rows, h_cols]).ravel()  # PMI of the held-out pairs
    x_eval = pmi_held - np.log(SHIFT)  # shifted PMI of held-out pairs
    y_eval = np.einsum("bd,bd->b", u_sgns[h_rows], v_sgns[h_cols])  # SGNS dot products
    rho_p = float(stats.pearsonr(x_eval, y_eval)[0])  # Pearson correlation
    rho_s = float(stats.spearmanr(x_eval, y_eval)[0])  # Spearman correlation
    slope, intercept = np.polyfit(x_eval, y_eval, 1)  # ordinary least squares fit
    print("held-out pairs = %d | Pearson r = %.4f | Spearman rho = %.4f" % (len(x_eval), rho_p, rho_s))  # correlation report
    print("fit: u_w dot v_c = %.4f * (PMI - log k) + %.4f" % (slope, intercept))  # fitted line
    probes = ["language", "king"]  # two probe words
    nn_svd = {p: cosine_neighbours(w_svd, word2id, vocab, p) for p in probes}  # SVD neighbours
    nn_sgns = {p: cosine_neighbours(u_sgns, word2id, vocab, p) for p in probes}  # SGNS neighbours
    for p in probes:  # report both models
        print("SVD  %-8s -> %s" % (p, ", ".join("%s(%.2f)" % (w, c) for w, c in nn_svd[p])))  # SVD list
        print("SGNS %-8s -> %s" % (p, ", ".join("%s(%.2f)" % (w, c) for w, c in nn_sgns[p])))  # SGNS list
    fig = make_figure(ppmi, sppmi, x_eval, y_eval, rho_p, rho_s, slope, intercept, probes, nn_svd, nn_sgns)  # build the figure
    fig.savefig(FIG_PATH, bbox_inches="tight")  # save the figure
    plt.close(fig)  # release memory
    import shutil  # file copy helper
    shutil.copy2(FIG_PATH, os.path.join(COPY_DIR, os.path.basename(FIG_PATH)))  # mirror the figure
    order_csv = np.argsort(-ints[held])  # sort held-out rows by count
    lines = ["word,context,count,pmi,sppmi,sgns_dot"]  # CSV header
    for k in order_csv:  # one row per held-out pair
        row, col = int(h_rows[k]), int(h_cols[k])  # word and context ids
        sp = max(float(pmi_held[k]) - np.log(SHIFT), 0.0)  # shifted PPMI for k=5
        lines.append("%s,%s,%d,%.6f,%.6f,%.6f" % (vocab[row], vocab[col], ints[held][k], pmi_held[k], sp, y_eval[k]))  # CSV row
    with open(CSV_PATH, "w", encoding="utf-8-sig") as fh:  # utf-8-sig for Excel
        fh.write("\n".join(lines) + "\n")  # write all rows
    print("figure -> %s" % FIG_PATH)  # figure path
    print("csv    -> %s (%d rows)" % (CSV_PATH, len(lines) - 1))  # csv path and size
    print("total runtime = %.1f s" % (time.time() - t_start))  # runtime report


if __name__ == "__main__":  # script entry point
    main()  # run the demo
