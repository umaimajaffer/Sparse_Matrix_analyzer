# backend.py
import time
import matplotlib.pyplot as plt

# MTX VALIDATION
def validate_mtx_content(content):
    lines = [l.strip() for l in content.splitlines()
             if l.strip() and not l.startswith('%')]

    if len(lines) < 2:
        raise ValueError("Invalid MTX file")

    try:
        r, c, nnz = map(int, lines[0].split())
        if r <= 0 or c <= 0 or nnz < 0:
            raise ValueError
    except:
        raise ValueError("Invalid MTX header")


# READ MTX FROM STRING
def read_mtx_from_string(content):
    validate_mtx_content(content)

    rows, cols, vals = [], [], []
    n_rows = n_cols = 0
    header_read = False

    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith('%'):
            continue

        if not header_read:
            n_rows, n_cols, _ = map(int, line.split())
            header_read = True
            continue

        r, c, *v = line.split()
        rows.append(int(r) - 1)
        cols.append(int(c) - 1)
        vals.append(float(v[0]) if v else 1.0)

    return rows, cols, vals, (n_rows, n_cols)


# BASIC MATRIX INFO
def show_info(rows, cols, vals, shape):
    return {
        "rows": shape[0],
        "cols": shape[1],
        "nnz": len(vals),
        "density": len(vals) / (shape[0] * shape[1])
    }


# SHAPE VALIDATION
def validate_same_shape(shape_a, shape_b):
    if shape_a != shape_b:
        raise ValueError("Matrices must have same shape")


def validate_multiplication(shape_a, shape_b):
    if shape_a[1] != shape_b[0]:
        raise ValueError("Invalid shapes for multiplication")


# COO → CSR
def coo_to_csr(rows, cols, vals, shape):
    m, _ = shape
    nnz = len(vals)

    indptr = [0] * (m + 1)
    indices = [0] * nnz
    data = [0] * nnz

    for r in rows:
        indptr[r + 1] += 1

    for i in range(1, len(indptr)):
        indptr[i] += indptr[i - 1]

    temp = indptr[:-1].copy()
    for i in range(nnz):
        r = rows[i]
        pos = temp[r]
        indices[pos] = cols[i]
        data[pos] = vals[i]
        temp[r] += 1

    return indptr, indices, data


# COO → CSC
def coo_to_csc(rows, cols, vals, shape):
    _, n = shape
    nnz = len(vals)

    indptr = [0] * (n + 1)
    indices = [0] * nnz
    data = [0] * nnz

    for c in cols:
        indptr[c + 1] += 1

    for i in range(1, len(indptr)):
        indptr[i] += indptr[i - 1]

    temp = indptr[:-1].copy()
    for i in range(nnz):
        c = cols[i]
        pos = temp[c]
        indices[pos] = rows[i]
        data[pos] = vals[i]
        temp[c] += 1

    return indptr, indices, data


# ADDITION AND SUBSTRACTION
def add_coo(A, B, shape, subtract=False):
    result = {}

    for r, c, v in zip(*A):
        result[(r, c)] = v

    for r, c, v in zip(*B):
        result[(r, c)] = result.get((r, c), 0) + (-v if subtract else v)
        if result[(r, c)] == 0:
            del result[(r, c)]

    if result:
        rows, cols, vals = zip(*[(r, c, v) for (r, c), v in result.items()])
        return list(rows), list(cols), list(vals), shape
    else:
        return [], [], [], shape


# MULTIPLICATION
def multiply_csr_csc(A_csr, B_csc, A_shape, B_shape):
    validate_multiplication(A_shape, B_shape)

    A_indptr, A_idx, A_val = A_csr
    B_indptr, B_idx, B_val = B_csc

    m, p = A_shape[0], B_shape[1]
    C = {}

    for i in range(m):
        for a in range(A_indptr[i], A_indptr[i + 1]):
            k = A_idx[a]
            for b in range(B_indptr[k], B_indptr[k + 1]):
                j = B_idx[b]
                C[(i, j)] = C.get((i, j), 0) + A_val[a] * B_val[b]

    if C:
        rows, cols, vals = zip(*[(r, c, v) for (r, c), v in C.items()])
        return list(rows), list(cols), list(vals), (m, p)
    else:
        return [], [], [], (m, p)


# TRANSPOSE
def transpose(rows, cols, vals, shape):
    return cols, rows, vals, (shape[1], shape[0])


# TIMINGS
def timed(func, *args):
    start = time.perf_counter()
    result = func(*args)
    return result, time.perf_counter() - start

def save_mtx(path, rows, cols, vals, shape):
    with open(path, "w") as f:
        f.write("% Matrix saved by Sparse Matrix Analyzer\n")
        f.write(f"{shape[0]} {shape[1]} {len(vals)}\n")
        for r, c, v in zip(rows, cols, vals):
            f.write(f"{r+1} {c+1} {v}\n")
            
def plot_sparsity(rows, cols, shape, title):
    plt.figure()
    plt.scatter(cols, rows, s=5, c="navy")
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Columns")
    plt.ylabel("Rows")
    plt.tight_layout()
