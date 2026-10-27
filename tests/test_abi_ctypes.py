"""ABI smoke test via ctypes (CONSTRUCTION_PLAN W4/W6, Phase 1 gate part 1).

Compiles sdk/examples/tool_s/tool_s_cpu.cpp on the fly (needs a C++17 g++
somewhere on PATH or in the active env), drives it through the exact C ABI
declared in sdk/include/molink/abi.h, and checks energies/forces against the
numpy analytic oracle in sdk/examples/tool_s/reference.py.

Skips (not fails) when no compiler is available — this is a node-capability
test, run for real on dev machines and CI-with-compiler.
"""

import ctypes
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP = os.path.join(ROOT, "sdk", "examples", "tool_s", "tool_s_cpu.cpp")
INCLUDE = os.path.join(ROOT, "sdk", "include")
SO = os.path.join(ROOT, "build", "libmolink_tool_s_cpu.so")

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "tool_s_reference",
    os.path.join(ROOT, "sdk", "examples", "tool_s", "reference.py"))
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
DEFAULT_K = _ref.DEFAULT_K
harmonic_energy_forces = _ref.harmonic_energy_forces

import numpy as np  # noqa: E402

MOLINK_OK = 0
# must mirror sdk/include/molink/abi.h exactly (DEVICE=0, HOST=1, EXTERNAL=2)
MOLINK_LOC_DEVICE, MOLINK_LOC_HOST, MOLINK_LOC_EXTERNAL = 0, 1, 2
MOLINK_ACCESS_READ, MOLINK_ACCESS_WRITE = 1, 2
MOLINK_ABI_VERSION = 0x00010000


class Slot(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("ptr", ctypes.c_void_p),
                ("nbytes", ctypes.c_size_t), ("location", ctypes.c_int),
                ("access", ctypes.c_int)]


class BufferMap(ctypes.Structure):
    _fields_ = [("slots", ctypes.POINTER(Slot)), ("n_slots", ctypes.c_size_t)]


class ManifestDesc(ctypes.Structure):
    _fields_ = [("manifest_json", ctypes.c_char_p), ("manifest_len", ctypes.c_size_t),
                ("variant_id", ctypes.c_char_p), ("abi_version", ctypes.c_uint32)]


def find_gxx():
    for cand in (os.path.join(sys.prefix, "bin", "x86_64-conda-linux-gnu-g++"), "g++"):
        try:
            subprocess.run([cand, "--version"], capture_output=True, check=True)
            return cand
        except (OSError, subprocess.CalledProcessError):
            continue
    return None


def build_once() -> None:
    os.makedirs(os.path.dirname(SO), exist_ok=True)
    if os.path.exists(SO) and os.path.getmtime(SO) >= os.path.getmtime(CPP):
        return
    gxx = find_gxx()
    if gxx is None:
        raise unittest.SkipTest("no C++ compiler available")
    subprocess.run([gxx, "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra",
                    f"-I{INCLUDE}", CPP, "-o", SO], check=True,
                   capture_output=True, text=True)


def load_lib():
    build_once()
    lib = ctypes.CDLL(SO)
    lib.molink_module_create.argtypes = [ctypes.POINTER(ManifestDesc),
                                         ctypes.POINTER(ctypes.c_void_p)]
    lib.molink_module_create.restype = ctypes.c_int
    lib.molink_module_destroy.argtypes = [ctypes.c_void_p]
    lib.molink_module_select_variant.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.molink_module_enqueue.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p),
                                          ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    lib.molink_module_enqueue.restype = ctypes.c_int
    lib.molink_module_bind_buffers.argtypes = [ctypes.c_void_p, ctypes.POINTER(BufferMap)]
    lib.molink_module_bind_buffers.restype = ctypes.c_int
    lib.molink_module_last_error.argtypes = [ctypes.c_void_p]
    lib.molink_module_last_error.restype = ctypes.c_char_p
    return lib


class TestAbiCtypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_lib()

    def make_module(self):
        desc = ManifestDesc(
            manifest_json=b'{"name":"tool_s","abi_version":"0.1"}',
            manifest_len=32, variant_id=b"cpu_vectorized",
            abi_version=MOLINK_ABI_VERSION)
        handle = ctypes.c_void_p()
        rc = self.lib.molink_module_create(ctypes.byref(desc), ctypes.byref(handle))
        self.assertEqual(rc, MOLINK_OK, self.lib.molink_module_last_error(handle))
        self.assertTrue(handle.value)
        rc = self.lib.molink_module_select_variant(handle, b"cpu_vectorized")
        self.assertEqual(rc, MOLINK_OK)
        return handle

    def bind_raw(self, handle, slots_spec):
        """Bind without asserting; returns the raw status code."""
        # keep the bytes alive: assigning a struct into a ctypes array does
        # NOT retain the c_char_p temporaries (dangling-name classic)
        names = [name.encode() for name, _arr, _acc in slots_spec]
        slots = (Slot * len(slots_spec))()
        for i, ((_name, arr, access), nb) in enumerate(zip(slots_spec, names)):
            slots[i] = Slot(nb, arr.ctypes.data, arr.nbytes, MOLINK_LOC_HOST, access)
        bmap = BufferMap(slots, len(slots_spec))
        return self.lib.molink_module_bind_buffers(handle, ctypes.byref(bmap))

    def bind(self, handle, slots_spec):
        rc = self.bind_raw(handle, slots_spec)
        self.assertEqual(rc, MOLINK_OK,
                         self.lib.molink_module_last_error(handle))

    def enqueue(self, handle):
        rc = self.lib.molink_module_enqueue(handle, None, None, 0, None)
        self.assertEqual(rc, MOLINK_OK, self.lib.molink_module_last_error(handle))

    def test_round_trip_matches_oracle(self):
        rng = np.random.default_rng(7)
        n = 64
        pos = rng.normal(scale=0.2, size=(n, 3)).astype(np.float32)
        ref = np.zeros((n, 3))
        forces = np.zeros((n, 3), dtype=np.float32)
        energy = np.zeros(1, dtype=np.float64)

        handle = self.make_module()
        try:
            self.bind(handle, [
                ("positions", pos.ravel(), MOLINK_ACCESS_READ),
                ("ref_positions", ref.astype(np.float64).ravel(), MOLINK_ACCESS_READ),
                ("forces_s", forces.ravel(), MOLINK_ACCESS_WRITE),
                ("energy_s", energy, MOLINK_ACCESS_WRITE),
            ])
            self.enqueue(handle)
        finally:
            self.lib.molink_module_destroy(handle)

        e_ref, f_ref = harmonic_energy_forces(pos.astype(np.float64), ref, DEFAULT_K)
        self.assertLess(abs(energy[0] - e_ref) / e_ref, 1e-12,
                        f"energy {energy[0]} vs oracle {e_ref}")
        rel = np.max(np.abs(forces - f_ref.astype(np.float32)))
        denom = max(float(np.max(np.abs(f_ref))), 1e-30)
        self.assertLess(rel / denom, 1e-6,
                        f"max force mismatch {rel} (scale {denom})")

    def test_rejects_incomplete_buffer_map(self):
        handle = self.make_module()
        try:
            pos = np.zeros((8, 3), dtype=np.float32)
            slots = (Slot * 1)()
            slots[0] = Slot(b"positions", pos.ctypes.data, pos.nbytes,
                            MOLINK_LOC_HOST, MOLINK_ACCESS_READ)
            bmap = BufferMap(slots, 1)
            rc = self.lib.molink_module_bind_buffers(handle, ctypes.byref(bmap))
            self.assertNotEqual(rc, MOLINK_OK)
            err = self.lib.molink_module_last_error(handle)
            self.assertTrue(err and b"incomplete" in err, err)
        finally:
            self.lib.molink_module_destroy(handle)

    def test_rejects_unknown_variant(self):
        handle = self.make_module()
        try:
            rc = self.lib.molink_module_select_variant(handle, b"native_cuda")
            self.assertNotEqual(rc, MOLINK_OK)
        finally:
            self.lib.molink_module_destroy(handle)

    def test_enqueue_before_bind_fails(self):
        handle = self.make_module()
        try:
            rc = self.lib.molink_module_enqueue(handle, None, None, 0, None)
            self.assertNotEqual(rc, MOLINK_OK)
        finally:
            self.lib.molink_module_destroy(handle)

    # ---- F1: bind must reject undersized / read-only / malformed slots -----

    def test_rejects_undersized_force_buffer_and_leaves_no_binding(self):
        handle = self.make_module()
        try:
            n = 2
            pos = np.ones((n, 3), dtype=np.float32)
            ref = np.zeros((n, 3))
            # full-size backing allocation; declare a single float to the ABI
            forces = np.full((n, 3), 12345.0, dtype=np.float32)
            declared = forces.ravel()[:1]
            energy = np.zeros(1)
            rc = self.bind_raw(handle, [
                ("positions", pos.ravel(), MOLINK_ACCESS_READ),
                ("ref_positions", ref.ravel(), MOLINK_ACCESS_READ),
                ("forces_s", declared, MOLINK_ACCESS_WRITE),
                ("energy_s", energy, MOLINK_ACCESS_WRITE),
            ])
            self.assertNotEqual(rc, MOLINK_OK)
            err = self.lib.molink_module_last_error(handle)
            self.assertTrue(err and b"forces_s" in err, err)
            # a failed bind leaves nothing executable behind
            rc = self.lib.molink_module_enqueue(handle, None, None, 0, None)
            self.assertNotEqual(rc, MOLINK_OK)
            self.assertTrue(np.all(forces == 12345.0))  # nothing was written
        finally:
            self.lib.molink_module_destroy(handle)

    def test_rejects_readonly_output_slots(self):
        handle = self.make_module()
        try:
            n = 2
            pos = np.ones((n, 3), dtype=np.float32)
            ref = np.zeros((n, 3))
            forces = np.zeros((n, 3), dtype=np.float32)
            energy = np.zeros(1)
            head = [
                ("positions", pos.ravel(), MOLINK_ACCESS_READ),
                ("ref_positions", ref.ravel(), MOLINK_ACCESS_READ),
            ]
            rc = self.bind_raw(handle, head + [
                ("forces_s", forces.ravel(), MOLINK_ACCESS_READ),
                ("energy_s", energy, MOLINK_ACCESS_WRITE)])
            self.assertNotEqual(rc, MOLINK_OK)
            rc = self.bind_raw(handle, head + [
                ("forces_s", forces.ravel(), MOLINK_ACCESS_WRITE),
                ("energy_s", energy, MOLINK_ACCESS_READ)])
            self.assertNotEqual(rc, MOLINK_OK)
        finally:
            self.lib.molink_module_destroy(handle)

    def test_rejects_duplicate_slot(self):
        handle = self.make_module()
        try:
            n = 2
            pos = np.ones((n, 3), dtype=np.float32)
            ref = np.zeros((n, 3))
            forces = np.zeros((n, 3), dtype=np.float32)
            energy = np.zeros(1)
            rc = self.bind_raw(handle, [
                ("positions", pos.ravel(), MOLINK_ACCESS_READ),
                ("positions", pos.ravel(), MOLINK_ACCESS_READ),
                ("ref_positions", ref.ravel(), MOLINK_ACCESS_READ),
                ("forces_s", forces.ravel(), MOLINK_ACCESS_WRITE),
                ("energy_s", energy, MOLINK_ACCESS_WRITE),
            ])
            self.assertNotEqual(rc, MOLINK_OK)
        finally:
            self.lib.molink_module_destroy(handle)

    def test_rejects_misaligned_positions(self):
        handle = self.make_module()
        try:
            buf = ctypes.create_string_buffer(3 * 2 * 4 + 1)
            misaligned = ctypes.addressof(buf) + 1
            ref = np.zeros((2, 3))
            forces = np.zeros((2, 3), dtype=np.float32)
            energy = np.zeros(1)
            slots = (Slot * 4)(
                Slot(b"positions", misaligned, 24, MOLINK_LOC_HOST, MOLINK_ACCESS_READ),
                Slot(b"ref_positions", ref.ctypes.data, ref.nbytes,
                     MOLINK_LOC_HOST, MOLINK_ACCESS_READ),
                Slot(b"forces_s", forces.ctypes.data, forces.nbytes,
                     MOLINK_LOC_HOST, MOLINK_ACCESS_WRITE),
                Slot(b"energy_s", energy.ctypes.data, energy.nbytes,
                     MOLINK_LOC_HOST, MOLINK_ACCESS_WRITE),
            )
            bmap = BufferMap(slots, 4)
            rc = self.lib.molink_module_bind_buffers(handle, ctypes.byref(bmap))
            self.assertNotEqual(rc, MOLINK_OK)
        finally:
            self.lib.molink_module_destroy(handle)

    # ---- F3: enqueue consumes the binding (rule B1) -------------------------

    def test_enqueue_consumes_binding_until_rebind(self):
        handle = self.make_module()
        try:
            n = 2
            ref = np.zeros((n, 3))
            forces = np.zeros((n, 3), dtype=np.float32)
            energy = np.zeros(1)
            tail = [
                ("ref_positions", ref.ravel(), MOLINK_ACCESS_READ),
                ("forces_s", forces.ravel(), MOLINK_ACCESS_WRITE),
                ("energy_s", energy, MOLINK_ACCESS_WRITE),
            ]

            pos1 = np.full((n, 3), 0.1, dtype=np.float32)
            self.bind(handle, [("positions", pos1.ravel(), MOLINK_ACCESS_READ)] + tail)
            self.enqueue(handle)
            e1 = energy[0]

            # rule B1: the first enqueue consumed the binding — a second one
            # without rebind must fail instead of reusing stale pointers
            rc = self.lib.molink_module_enqueue(handle, None, None, 0, None)
            self.assertNotEqual(rc, MOLINK_OK)

            pos2 = np.full((n, 3), 0.3, dtype=np.float32)
            self.bind(handle, [("positions", pos2.ravel(), MOLINK_ACCESS_READ)] + tail)
            self.enqueue(handle)
            e2 = energy[0]

            e1_ref, _ = harmonic_energy_forces(pos1.astype(np.float64), ref, DEFAULT_K)
            e2_ref, _ = harmonic_energy_forces(pos2.astype(np.float64), ref, DEFAULT_K)
            self.assertLess(abs(e1 - e1_ref) / e1_ref, 1e-12)
            self.assertLess(abs(e2 - e2_ref) / e2_ref, 1e-12)
        finally:
            self.lib.molink_module_destroy(handle)


if __name__ == "__main__":
    unittest.main()
