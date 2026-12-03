"""Tests of the double-instantiation gate, negative controls included."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import precision_coverage as pc  # noqa: E402

ROOT = pc.ROOT
NAMES = {"axpy", "dot", "gemm", "copy"}


def credited(source, names=NAMES):
    with tempfile.NamedTemporaryFile("w", suffix=".cu", dir=ROOT / "test" / "cuda") as f:
        f.write(source)
        f.flush()
        return {(c.surface, c.name) for c in pc.credited_calls(pathlib.Path(f.name), names)}


KERNEL = """
template <typename T> __global__ void k(T* x, T* y) { glass::block::axpy<T>(4, T(1), x, y); }
template <typename T> static int run(int argc, char** argv) { k<T><<<1, 32>>>(0, 0); return 0; }
"""


class DoubleInstantiation(unittest.TestCase):
    def test_reachable_from_run_double(self):
        main = "int main(int c, char** v) { return f(c, v) ? run<double>(c, v) : run<float>(c, v); }"
        self.assertEqual(credited(KERNEL + main), {("glass::block::", "axpy")})

    def test_float_only_driver_gets_no_credit(self):
        # The switch helper alone is not evidence: nothing instantiates double.
        main = ("int main(int c, char** v) { return glass_test_pop_f64(c, v) "
                "? run<float>(c, v) : run<float>(c, v); }")
        self.assertEqual(credited(KERNEL + main), set())

    def test_explicit_double_call(self):
        src = "__global__ void k(double* x) { glass::block::dot<double, 8>(x, x); }"
        self.assertEqual(credited(src), {("glass::block::", "dot")})

    def test_template_never_instantiated_on_double(self):
        src = KERNEL + """
        template <typename T> __global__ void other(T* x) { glass::block::copy<T>(4, x, x); }
        int main(int c, char** v) { other<float><<<1, 32>>>(0); return run<double>(c, v); }
        """
        self.assertEqual(credited(src), {("glass::block::", "axpy")})

    def test_macro_pasted_callee_and_kernel(self):
        src = """
        #define TIER(FN, ...) glass::warp::FN<T>(__VA_ARGS__)
        #define DEF(N) template <typename T> __global__ void k_##N(T* a) { TIER(gemm, a, a, a); }
        DEF(4)
        template <typename T> static int run() { k_4<T><<<1, 32>>>(0); return 0; }
        int main() { return run<double>(); }
        """
        self.assertEqual(credited(src), {("glass::warp::", "gemm")})

    def test_macro_redefined_after_undef(self):
        src = """
        template <typename T, int N> __global__ void ka(T* a) { glass::block::dot<T, N>(a, a); }
        template <typename T, int N> __global__ void kb(T* a) { glass::block::copy<T>(N, a, a); }
        template <typename T> static int run() {
            #define DN(N) ka<T, N><<<1, 32>>>(0);
            DN(4)
            #undef DN
            #define DN(N) kb<float, N><<<1, 32>>>(0);
            DN(4)
            #undef DN
            return 0;
        }
        int main() { return run<double>(); }
        """
        self.assertEqual(credited(src), {("glass::block::", "dot")})

    def test_deduced_launcher_from_live_template(self):
        src = """
        template <typename T> __global__ void k(T* a) { glass::block::copy<T>(4, a, a); }
        template <typename T> static void launch(T* a) { k<T><<<1, 32>>>(a); }
        template <typename T> static int run() { T* a = 0; launch(a); return 0; }
        int main() { return run<double>(); }
        """
        self.assertEqual(credited(src), {("glass::block::", "copy")})


class RealDriverNegativeControl(unittest.TestCase):
    """Turning the L1 driver's double branch into float must drop every credit
    for calls that take the driver's type parameter."""

    def test_l1_driver(self):
        path = ROOT / "test" / "cuda" / "test_l1.cu"
        names = {"axpy", "dot_fast", "copy", "swap", "reduce_fast", "elementwise_add"}
        live = pc.credited_calls(path, names)
        self.assertEqual({c.name for c in live}, names)
        self.assertIn("run<double>", path.read_text())
        dead = pc.credited_calls(path, names,
                                 edit=lambda s: s.replace("run<double>", "run<float>"))
        self.assertEqual(dead, [])


if __name__ == "__main__":
    unittest.main()
