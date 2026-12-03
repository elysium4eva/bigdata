"""Lecture 10 / Task B: GloVe weighted least squares and the co-occurrence ratio table."""  # module docstring
import os  # filesystem paths
import time  # runtime measurement
import collections  # counting helpers
import unicodedata  # text normalisation
import numpy as np  # arrays and linear algebra
import matplotlib  # plotting backend switch
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt  # figure creation
from matplotlib import gridspec  # panel layout
from matplotlib.colors import TwoSlopeNorm  # diverging colour scale
from scipy import sparse, stats  # sparse matrices and correlations
from scipy.sparse.linalg import svds  # truncated SVD

ROOT = r"D:\google\teaching\big data analytics\lecture notes 2026"  # project root
CORPUS = os.path.join(ROOT, "website", "data", "lecture10", "l10_corpus.txt")  # input corpus
FIG_DIR = os.path.join(ROOT, "website", "figures", "lecture10")  # figure folder
DATA_DIR = os.path.join(ROOT, "website", "data", "lecture10")  # data folder
COPY_DIR = os.path.join(ROOT, "lecture10-2026-szu", "figures")  # mirror figure folder
FIG_PATH = os.path.join(FIG_DIR, "fig_glove_ratio.png")  # output figure
CSV_PATH = os.path.join(DATA_DIR, "l10_glove_ratio.csv")  # ratio table
CSV_COS = os.path.join(DATA_DIR, "l10_glove_vs_svd_cos.csv")  # cosine comparison

VOCAB_SIZE = 3000  # vocabulary cut-off
WINDOW = 5  # symmetric context window
DIM = 100  # embedding dimension
XMAX = 100.0  # GloVe saturation point
EPOCHS = 300  # full-batch passes over non-zero entries
LR = 0.3  # AdaGrad base learning rate
SEED = 0  # reproducibility seed
PROBE_A = "training"  # left probe word
PROBE_B = "inference"  # right probe word
CONTEXTS = ["data", "rl", "parameters", "pretraining", "corpus", "compute", "batch", "decoding"]  # ratio-table contexts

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


def build_cooc(ids, n_vocab):  # weighted co-occurrence matrix
    """Count window pairs with 1/d weighting and keep integer counts too."""  # docstring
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
    mat = sparse.coo_matrix((vals, (keys[:, 0], keys[:, 1])), shape=(n_vocab, n_vocab))  # weighted co-occurrence
    return mat.tocsr(), integer  # CSR matrix and integer lookup


def train_glove(xmat, dim, epochs, lr, xmax):  # full-batch GloVe in numpy
    """Minimise sum f(X) (w_i dot w_j + b_i + b_j - log X)^2 with AdaGrad."""  # docstring
    rows, cols = xmat.nonzero()  # non-zero entries only
    vals = np.asarray(xmat[rows, cols]).ravel()  # their values
    nnz = len(rows)  # number of non-zero entries
    fw = np.minimum(1.0, (vals / xmax) ** 0.75)  # weighting function f(x)
    logx = np.log(vals)  # log co-occurrence counts
    rng = np.random.default_rng(SEED)  # deterministic initialisation
    w = (rng.random((xmat.shape[0], dim)) - 0.5) / dim  # word vectors
    v = (rng.random((xmat.shape[0], dim)) - 0.5) / dim  # context vectors
    b = np.zeros(xmat.shape[0])  # word biases
    bc = np.zeros(xmat.shape[0])  # context biases
    aw = np.ones((xmat.shape[0], dim))  # AdaGrad accumulator for w
    av = np.ones((xmat.shape[0], dim))  # AdaGrad accumulator for v
    ab = np.ones(xmat.shape[0])  # AdaGrad accumulator for b
    abc = np.ones(xmat.shape[0])  # AdaGrad accumulator for bc
    history = []  # loss per epoch
    start = time.time()  # training timer
    for epoch in range(epochs):  # pass over all non-zero entries
        pred = np.empty(nnz)  # predictions for every entry
        for s in range(0, nnz, 25000):  # chunked gather to bound memory
            sl = slice(s, s + 25000)  # current chunk
            pred[sl] = np.einsum("bd,bd->b", w[rows[sl]], v[cols[sl]])  # dot products
        err = pred + b[rows] + bc[cols] - logx  # residual
        g = 2.0 * fw * err  # derivative of the weighted square
        grad = sparse.csr_matrix((g, (rows, cols)), shape=xmat.shape)  # sparse gradient matrix
        gw = grad @ v  # gradient for w in one sparse product
        gv = grad.T @ w  # gradient for v in one sparse product
        gb = np.bincount(rows, weights=g, minlength=xmat.shape[0])  # gradient for b
        gbc = np.bincount(cols, weights=g, minlength=xmat.shape[0])  # gradient for bc
        aw += gw * gw  # accumulate squared gradients
        av += gv * gv  # accumulate squared gradients
        ab += gb * gb  # accumulate squared gradients
        abc += gbc * gbc  # accumulate squared gradients
        w -= lr * gw / (np.sqrt(aw) + 1e-8)  # AdaGrad step for w
        v -= lr * gv / (np.sqrt(av) + 1e-8)  # AdaGrad step for v
        b -= lr * gb / (np.sqrt(ab) + 1e-8)  # AdaGrad step for b
        bc -= lr * gbc / (np.sqrt(abc) + 1e-8)  # AdaGrad step for bc
        loss = float(np.sum(fw * err * err))  # weighted least-squares objective
        history.append(loss)  # record the objective
        if epoch % 100 == 0 or epoch == epochs - 1:  # sparse progress reporting
            print("glove epoch %3d | J = %.3f | %.1f s" % (epoch, loss, time.time() - start))  # progress line
    return w, v, b, bc, history, time.time() - start  # trained parameters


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


def pair_cosines(matrix, idxs):  # cosine matrix restricted to probes
    """Return the pairwise cosine similarity matrix for the probe indices."""  # docstring
    block = matrix[idxs]  # probe rows
    unit = block / (np.linalg.norm(block, axis=1, keepdims=True) + 1e-12)  # unit rows
    return unit @ unit.T  # Gram matrix of cosines


def make_figure(contexts, p_a, p_b, ratios, cos_svd, cos_glove, rho_p, rho_s, fit):  # two-panel figure
    """Draw the annotated ratio table and the GloVe-vs-SVD cosine scatter."""  # docstring
    fig = plt.figure(figsize=(13.6, 5.2))  # wide two-panel canvas
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)  # panel widths
    ax0 = fig.add_subplot(gs[0, 0])  # table panel
    ax0.axis("off")  # no axes for the table
    logs = np.log2(np.maximum(ratios, 1e-6))  # log2 ratios for colouring
    norm = TwoSlopeNorm(vmin=min(-5.0, logs.min()), vcenter=0.0, vmax=max(5.0, logs.max()))  # diverging scale
    cmap = plt.get_cmap("RdBu_r")  # blue = ratio < 1, red = ratio > 1
    cells = [[c, "%.5f" % pa, "%.5f" % pb, "%.2f" % r] for c, pa, pb, r in zip(contexts, p_a, p_b, ratios)]  # table body
    table = ax0.table(cellText=cells, colLabels=["context", "P(k|training)", "P(k|inference)", "ratio"], loc="center", cellLoc="center")  # render table
    table.auto_set_font_size(False)  # fixed font size
    table.set_fontsize(9.2)  # readable font
    table.scale(1.0, 1.62)  # row height
    for (row, col), cell in table.get_celld().items():  # style every cell
        cell.set_edgecolor("#a0aec0")  # light borders
        if row == 0:  # header row
            cell.set_facecolor("#edf2f7")  # light header background
            cell.set_text_props(weight="bold")  # bold headers
        elif col == 3:  # ratio column acts as the heatmap
            face = cmap(norm(logs[row - 1]))  # map log2 ratio to colour
            cell.set_facecolor(face)  # coloured background
            cell.set_text_props(color="white" if abs(logs[row - 1]) > 2.5 else "black")  # readable text
    ax0.set_title("(a) Co-occurrence ratio table", fontsize=11, pad=16)  # panel title
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)  # colour bar source
    cb = fig.colorbar(sm, ax=ax0, fraction=0.035, pad=0.02)  # draw the colour bar
    cb.set_label("log2 ratio", fontsize=8)  # colour bar label
    cb.ax.tick_params(labelsize=7)  # small ticks
    ax1 = fig.add_subplot(gs[0, 1])  # scatter panel
    ax1.scatter(cos_svd, cos_glove, s=16, alpha=0.55, color="#2b6cb0", linewidths=0)  # probe pairs
    grid = np.linspace(min(cos_svd.min(), cos_glove.min()), max(cos_svd.max(), cos_glove.max()), 40)  # diagonal support
    ax1.plot(grid, grid, color="#718096", lw=1.0, ls="--", label="y = x")  # identity line
    ax1.plot(grid, fit[0] * grid + fit[1], color="#c53030", lw=1.8, label="least-squares fit")  # fitted line
    ax1.set_xlabel("cosine similarity, SVD(PPMI)")  # x axis label
    ax1.set_ylabel("cosine similarity, GloVe")  # y axis label
    ax1.set_title("(b) GloVe vs SVD pairwise cosines", fontsize=11)  # panel title
    ax1.grid(alpha=0.25, lw=0.6)  # light grid
    ax1.legend(fontsize=8, loc="upper left", frameon=True)  # legend
    text = "Pearson r = %.3f\nSpearman rho = %.3f\nslope = %.3f" % (rho_p, rho_s, fit[0])  # correlation annotation
    ax1.text(0.97, 0.05, text, transform=ax1.transAxes, ha="right", va="bottom", fontsize=9, bbox=dict(fc="white", ec="#cbd5e0", alpha=0.9))  # stats box
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.12)  # explicit margins
    return fig  # finished figure


def main():  # driver
    """Run Task B end to end and write the figure plus the CSV files."""  # docstring
    t_start = time.time()  # global timer
    os.makedirs(FIG_DIR, exist_ok=True)  # ensure the figure folder exists
    os.makedirs(DATA_DIR, exist_ok=True)  # ensure the data folder exists
    os.makedirs(COPY_DIR, exist_ok=True)  # ensure the mirror folder exists
    tokens = load_tokens()  # read the corpus
    vocab, word2id, ids, freq = build_vocab(tokens)  # build the vocabulary
    print("corpus tokens = %d | vocabulary = %d" % (len(tokens), len(vocab)))  # corpus stats
    xmat, ints = build_cooc(ids, len(vocab))  # weighted and integer co-occurrences
    print("co-occurrence nnz = %d | density = %.5f | max X = %.2f" % (xmat.nnz, xmat.nnz / len(vocab) ** 2, xmat.max()))  # matrix stats
    w_g, v_g, b_g, bc_g, history, train_time = train_glove(xmat, DIM, EPOCHS, LR, XMAX)  # train GloVe
    w_glove = w_g + v_g  # standard GloVe word vector
    print("final GloVe J = %.3f | train time = %.1f s" % (history[-1], train_time))  # final objective
    rowsum = np.asarray(xmat.sum(axis=1)).ravel()  # context marginals
    a_id, b_id = word2id[PROBE_A], word2id[PROBE_B]  # probe rows
    p_a, p_b, ratios = [], [], []  # ratio-table columns
    print("%-12s %14s %14s %10s" % ("context", "P(k|" + PROBE_A + ")", "P(k|" + PROBE_B + ")", "ratio"))  # table header
    for k in CONTEXTS:  # every context word
        kid = word2id[k]  # context row
        pa = float(xmat[a_id, kid]) / rowsum[a_id]  # P(k | probe A)
        pb = float(xmat[b_id, kid]) / rowsum[b_id]  # P(k | probe B)
        p_a.append(pa)  # store probability
        p_b.append(pb)  # store probability
        ratios.append(pa / pb)  # store ratio
        print("%-12s %14.5f %14.5f %10.3f" % (k, pa, pb, pa / pb))  # ratio-table row
    row = np.asarray(xmat.sum(axis=1)).ravel()  # row marginals for PMI
    total = float(xmat.sum())  # total mass
    coo = xmat.tocoo()  # COO view
    pmi = np.log(coo.data * total / (row[coo.row] * row[coo.col]))  # PMI values
    ppmi = sparse.coo_matrix((np.maximum(pmi, 0.0), (coo.row, coo.col)), shape=xmat.shape).tocsr()  # PPMI matrix
    ppmi.eliminate_zeros()  # drop zeros
    u_svd, s_svd, _ = svds(ppmi, k=DIM)  # truncated SVD
    order = np.argsort(-s_svd)  # descending singular values
    u_svd = u_svd[:, order]  # reorder vectors
    s_svd = s_svd[order]  # reorder values
    w_svd = u_svd * np.sqrt(s_svd)  # spectral word vectors
    probes = [p for p in ["language", "model", "word", "training", "data", "learning", "king", "man", "woman", "vector",  # common in-vocabulary probes
                          "vectors", "neural", "network", "text", "sentence", "token", "attention", "reasoning", "human",  # second block
                          "machine", "search", "system", "task", "evaluation", "benchmark", "inference"] if p in word2id]  # keep only in-vocabulary words
    pidx = [word2id[p] for p in probes]  # probe indices
    cos_g = pair_cosines(w_glove, pidx)  # GloVe cosine matrix
    cos_s = pair_cosines(w_svd, pidx)  # SVD cosine matrix
    tri = np.triu_indices(len(probes), 1)  # upper triangle of pairs
    x_cos = cos_s[tri]  # SVD pair cosines
    y_cos = cos_g[tri]  # GloVe pair cosines
    rho_p = float(stats.pearsonr(x_cos, y_cos)[0])  # Pearson correlation of the two geometries
    rho_s = float(stats.spearmanr(x_cos, y_cos)[0])  # Spearman correlation, the headline number
    fit = np.polyfit(x_cos, y_cos, 1)  # least-squares slope and intercept
    print("probe set = %d words | pairwise cosines = %d" % (len(probes), len(x_cos)))  # comparison size
    print("cosine correlation: Pearson r = %.4f | Spearman rho = %.4f" % (rho_p, rho_s))  # headline number
    probes_nn = [p for p in [PROBE_A, "language", "king"] if p in word2id]  # neighbour probes
    for p in probes_nn:  # report neighbours for both models
        print("GloVe %-9s -> %s" % (p, ", ".join("%s(%.2f)" % (w, c) for w, c in cosine_neighbours(w_glove, word2id, vocab, p))))  # GloVe list
        print("SVD   %-9s -> %s" % (p, ", ".join("%s(%.2f)" % (w, c) for w, c in cosine_neighbours(w_svd, word2id, vocab, p))))  # SVD list
    fig = make_figure(CONTEXTS, np.array(p_a), np.array(p_b), np.array(ratios), x_cos, y_cos, rho_p, rho_s, fit)  # build figure
    fig.savefig(FIG_PATH, bbox_inches="tight")  # save figure
    plt.close(fig)  # release memory
    import shutil  # file copy helper
    shutil.copy2(FIG_PATH, os.path.join(COPY_DIR, os.path.basename(FIG_PATH)))  # mirror the figure
    lines = ["word,context,count_wk,p_word,p_other,ratio,log2_ratio"]  # ratio CSV header
    for k, pa, pb, ratio in zip(CONTEXTS, p_a, p_b, ratios):  # one row per context
        cnt = ints.get((a_id, word2id[k]), 0)  # integer co-occurrence count
        lines.append("%s,%s,%d,%.6f,%.6f,%.6f,%.6f" % (k, PROBE_A, cnt, pa, pb, ratio, np.log2(max(ratio, 1e-12))))  # CSV row
    with open(CSV_PATH, "w", encoding="utf-8-sig") as fh:  # utf-8-sig for Excel
        fh.write("\n".join(lines) + "\n")  # write the ratio table
    lines = ["word_a,word_b,cos_glove,cos_svd"]  # cosine CSV header
    for i, j in zip(tri[0], tri[1]):  # every unordered probe pair
        lines.append("%s,%s,%.6f,%.6f" % (probes[i], probes[j], cos_g[i, j], cos_s[i, j]))  # CSV row
    with open(CSV_COS, "w", encoding="utf-8-sig") as fh:  # utf-8-sig for Excel
        fh.write("\n".join(lines) + "\n")  # write the cosine table
    print("figure -> %s" % FIG_PATH)  # figure path
    print("csv    -> %s (%d rows)" % (CSV_PATH, len(CONTEXTS)))  # ratio CSV path
    print("csv    -> %s (%d rows)" % (CSV_COS, len(lines) - 1))  # cosine CSV path
    print("total runtime = %.1f s" % (time.time() - t_start))  # runtime report


if __name__ == "__main__":  # script entry point
    main()  # run the demo
