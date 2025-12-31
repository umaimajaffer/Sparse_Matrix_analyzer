import streamlit as st
import matplotlib.pyplot as plt
import time
from backend import *

st.set_page_config("Sparse Matrix Analyzer Pro", layout="wide")
st.title("✖️ SparseLab ✖️")

# ---------------- SESSION STATE ----------------
if "A" not in st.session_state: st.session_state.A = None
if "B" not in st.session_state: st.session_state.B = None
if "converted" not in st.session_state: st.session_state.converted = None
if "conv_fmt" not in st.session_state: st.session_state.conv_fmt = None
if "result" not in st.session_state: st.session_state.result = None

col1, col2, col3 = st.columns(3)

# ============================================================
# MATRIX A
# ============================================================
with col1:
    st.subheader("Matrix A")
    upA = st.file_uploader("Upload A (.mtx)", type="mtx", key="file_A")

    if st.button("Analyze Matrix A"):
        if upA:
            with st.spinner("Analyzing Matrix A..."):
                bar = st.progress(0)
                time.sleep(0.2)
                bar.progress(40)

                st.session_state.A, t = timed(
                    read_mtx_from_string, upA.getvalue().decode()
                )

                bar.progress(100)
            st.success(f"Matrix A loaded in {t:.6f}s")
        else:
            st.error("Upload Matrix A first")

    if st.session_state.A:
        st.json(show_info(*st.session_state.A))

# ============================================================
# CONVERSION (COO → CSR / CSC)
# ============================================================
with col2:
    st.subheader("Conversion")

    if st.session_state.A:
        r, c, v, s = st.session_state.A
        st.code(f"COO (before)\nRows: {r[:5]}\nCols: {c[:5]}\nVals: {v[:5]}")

        fmt = st.selectbox("Convert to", ["CSR", "CSC"])

        if st.button("Convert Matrix"):
            with st.spinner("Converting matrix..."):
                bar = st.progress(0)
                time.sleep(0.2)
                bar.progress(50)

                if fmt == "CSR":
                    conv, t = timed(coo_to_csr, r, c, v, s)
                else:
                    conv, t = timed(coo_to_csc, r, c, v, s)

                bar.progress(100)

            st.session_state.converted = conv
            st.session_state.conv_fmt = fmt
            st.success(f"Converted to {fmt} in {t:.6f}s")

        if st.session_state.converted:
            st.code(
                f"{st.session_state.conv_fmt} (after)\n"
                f"Indptr: {st.session_state.converted[0][:5]}\n"
                f"Indices: {st.session_state.converted[1][:5]}\n"
                f"Data: {st.session_state.converted[2][:5]}"
            )

# ============================================================
# OPERATIONS
# ============================================================
with col3:
    st.subheader("Operations")

    op = st.selectbox(
        "Operation",
        ["Transpose", "Addition", "Subtraction", "Multiplication"]
    )

    if op != "Transpose":
        upB = st.file_uploader("Upload B (.mtx)", type="mtx", key="file_B")
        if upB:
            st.session_state.B = read_mtx_from_string(upB.getvalue().decode())

    # Always show info for B if uploaded
    if st.session_state.B:
        st.json(show_info(*st.session_state.B))

    if st.button("Run Operation"):
        if not st.session_state.A:
            st.error("Matrix A missing")
        elif op != "Transpose" and not st.session_state.B:
            st.error("Matrix B missing")
        else:
            with st.spinner("Performing operation..."):
                bar = st.progress(0)
                time.sleep(0.2)
                bar.progress(40)

                if op == "Transpose":
                    res, t = timed(transpose, *st.session_state.A)

                elif op == "Addition":
                    validate_same_shape(
                        st.session_state.A[3],
                        st.session_state.B[3]
                    )
                    res, t = timed(
                        add_coo,
                        st.session_state.A[:3],
                        st.session_state.B[:3],
                        st.session_state.A[3],
                        False
                    )

                elif op == "Subtraction":
                    validate_same_shape(
                        st.session_state.A[3],
                        st.session_state.B[3]
                    )
                    res, t = timed(
                        add_coo,
                        st.session_state.A[:3],
                        st.session_state.B[:3],
                        st.session_state.A[3],
                        True
                    )

                elif op == "Multiplication":
                    A_csr = coo_to_csr(*st.session_state.A)
                    B_csc = coo_to_csc(*st.session_state.B)
                    res, t = timed(
                        multiply_csr_csc,
                        A_csr, B_csc,
                        st.session_state.A[3],
                        st.session_state.B[3]
                    )

                bar.progress(100)

            st.session_state.result = res
            st.success(f"{op} completed in {t:.6f}s")
            st.json(show_info(*res))

# ============================================================
# VISUALIZATION
# ============================================================
if st.session_state.result:
    st.subheader("Sparsity Visualization (Before & After)")

    v1, v2, v3 = st.columns(3)

    def plot_matrix(mtx, title):
        rows, cols, vals, shape = mtx
        # Downsample if too large
        max_points = 5000
        if len(rows) > max_points:
            import random
            idx = random.sample(range(len(rows)), max_points)
            rows = [rows[i] for i in idx]
            cols = [cols[i] for i in idx]
        plt.figure()
        plt.scatter(cols, rows, s=5, c="navy")
        plt.gca().invert_yaxis()
        plt.title(title)
        plt.xlabel("Columns")
        plt.ylabel("Rows")
        plt.tight_layout()
        st.pyplot(plt)
        plt.clf()

    with v1:
        st.markdown("**Matrix A**")
        plot_matrix(st.session_state.A, "Matrix A")

    with v2:
        if st.session_state.B:
            st.markdown("**Matrix B**")
            plot_matrix(st.session_state.B, "Matrix B")

    with v3:
        st.markdown("**Result Matrix**")
        plot_matrix(st.session_state.result, "Result")
