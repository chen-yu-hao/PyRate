#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define PYRATE_HAS_SSE2 1
#else
#define PYRATE_HAS_SSE2 0
#endif

namespace {

constexpr double kBoltzmann = 1.380649e-23;
constexpr double kPlanck = 6.62607015e-34;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHbar = kPlanck / (2.0 * kPi);
constexpr double kLightSpeed = 299792458.0;
constexpr double kLn2 = 0.693147180559945309417232121458176568;

constexpr Py_ssize_t kMinEnergyGridPoints = 20;
constexpr Py_ssize_t kMaxEnergyGridPoints = 10000000;
constexpr Py_ssize_t kMaxBeyerSwinehartGrains = 100000000;

class PyObjectRef {
public:
    explicit PyObjectRef(PyObject* ptr = nullptr) noexcept : ptr_(ptr) {}
    ~PyObjectRef() { Py_XDECREF(ptr_); }

    PyObjectRef(const PyObjectRef&) = delete;
    PyObjectRef& operator=(const PyObjectRef&) = delete;

    PyObjectRef(PyObjectRef&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    PyObjectRef& operator=(PyObjectRef&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    PyObject* get() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }
    PyObject* release() noexcept { return std::exchange(ptr_, nullptr); }

    void reset(PyObject* ptr = nullptr) noexcept {
        Py_XDECREF(ptr_);
        ptr_ = ptr;
    }

private:
    PyObject* ptr_;
};

class PyBufferGuard {
public:
    PyBufferGuard() noexcept = default;
    ~PyBufferGuard() {
        if (acquired_) {
            PyBuffer_Release(&view_);
        }
    }

    PyBufferGuard(const PyBufferGuard&) = delete;
    PyBufferGuard& operator=(const PyBufferGuard&) = delete;

    bool acquire(PyObject* object, int flags) noexcept {
        if (acquired_) {
            PyBuffer_Release(&view_);
            acquired_ = false;
        }
        if (PyObject_GetBuffer(object, &view_, flags) != 0) {
            return false;
        }
        acquired_ = true;
        return true;
    }

    const Py_buffer& view() const noexcept { return view_; }
    Py_buffer& view() noexcept { return view_; }

private:
    Py_buffer view_{};
    bool acquired_{false};
};

class GilRelease {
public:
    GilRelease() noexcept : state_(PyEval_SaveThread()) {}
    ~GilRelease() {
        if (state_ != nullptr) {
            PyEval_RestoreThread(state_);
        }
    }

    GilRelease(const GilRelease&) = delete;
    GilRelease& operator=(const GilRelease&) = delete;

private:
    PyThreadState* state_;
};

template <typename Fn>
PyObject* run_safely(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    } catch (const std::length_error&) {
        PyErr_NoMemory();
        return nullptr;
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_RuntimeError, exc.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected C++ exception in native kernel");
        return nullptr;
    }
}

bool is_little_endian_host() noexcept {
    const std::uint16_t one = 1;
    unsigned char first_byte = 0;
    std::memcpy(&first_byte, &one, 1);
    return first_byte == 1;
}

bool is_native_double_format(const char* fmt) noexcept {
    if (fmt == nullptr) {
        return false;
    }
    if (fmt[0] == 'd' && fmt[1] == '\0') {
        return true;
    }
    if ((fmt[0] == '@' || fmt[0] == '=') && fmt[1] == 'd' && fmt[2] == '\0') {
        return true;
    }
    if (is_little_endian_host()) {
        return fmt[0] == '<' && fmt[1] == 'd' && fmt[2] == '\0';
    }
    return (fmt[0] == '>' || fmt[0] == '!') && fmt[1] == 'd' && fmt[2] == '\0';
}

bool extract_double_vector(PyObject* object, std::vector<double>& values, const char* name) {
    if (PyUnicode_Check(object) || PyBytes_Check(object) || PyByteArray_Check(object)) {
        PyErr_Format(PyExc_TypeError, "%s must be a 1-D float64 buffer or sequence of real numbers",
                     name);
        return false;
    }

    if (PyObject_CheckBuffer(object) != 0) {
        PyBufferGuard guard;
        if (!guard.acquire(object, PyBUF_FORMAT | PyBUF_STRIDES)) {
            return false;
        }
        const Py_buffer& view = guard.view();
        if (view.itemsize != static_cast<Py_ssize_t>(sizeof(double)) ||
            !is_native_double_format(view.format)) {
            PyErr_Format(PyExc_TypeError,
                         "%s buffer must have native float64 ('d') dtype (got format '%s')",
                         name, view.format != nullptr ? view.format : "");
            return false;
        }
        if (view.ndim != 1 || view.shape == nullptr) {
            PyErr_Format(PyExc_ValueError, "%s must be a one-dimensional array (got ndim=%d)",
                         name, view.ndim);
            return false;
        }
        const Py_ssize_t length = view.shape[0];
        if (length < 0) {
            PyErr_Format(PyExc_ValueError, "%s has invalid negative length", name);
            return false;
        }
        const auto count = static_cast<std::size_t>(length);
        values.resize(count);
        if (count > 0) {
            if (view.buf == nullptr) {
                PyErr_Format(PyExc_ValueError, "%s buffer data pointer is null", name);
                return false;
            }
            if (PyBuffer_IsContiguous(&view, 'C') != 0) {
                std::memcpy(values.data(), view.buf, count * sizeof(double));
            } else {
                if (view.strides == nullptr) {
                    PyErr_Format(PyExc_BufferError, "%s strided buffer is missing stride metadata",
                                 name);
                    return false;
                }
                const char* base = static_cast<const char*>(view.buf);
                const Py_ssize_t stride = view.strides[0];
                for (Py_ssize_t index = 0; index < length; ++index) {
                    double element = 0.0;
                    std::memcpy(&element, base + index * stride, sizeof(double));
                    values[static_cast<std::size_t>(index)] = element;
                }
            }
        }
        for (const double value : values) {
            if (!std::isfinite(value)) {
                PyErr_Format(PyExc_ValueError, "%s must contain only finite real numbers", name);
                return false;
            }
        }
        return true;
    }

    PyObjectRef sequence(PySequence_Fast(object, "expected a sequence of real numbers"));
    if (!sequence) {
        return false;
    }
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(sequence.get());
    values.resize(static_cast<std::size_t>(size));
    PyObject** items = PySequence_Fast_ITEMS(sequence.get());
    for (Py_ssize_t index = 0; index < size; ++index) {
        PyObject* item = items[index];
        if (PyFloat_CheckExact(item)) {
            const double value = PyFloat_AS_DOUBLE(item);
            if (!std::isfinite(value)) {
                PyErr_Format(PyExc_ValueError, "%s must contain only finite real numbers", name);
                return false;
            }
            values[static_cast<std::size_t>(index)] = value;
            continue;
        }
        if (PyBool_Check(item) || PyUnicode_Check(item) || PyBytes_Check(item) ||
            PyByteArray_Check(item) || PyList_Check(item) || PyTuple_Check(item)) {
            PyErr_Format(PyExc_TypeError, "%s must contain only real numbers", name);
            return false;
        }
        if (PyObject_CheckBuffer(item) != 0) {
            PyBufferGuard item_guard;
            if (!item_guard.acquire(item, PyBUF_SIMPLE)) {
                PyErr_Clear();
                PyErr_Format(PyExc_TypeError, "%s must contain only scalar real numbers", name);
                return false;
            }
            // Reject multi-element / >0-D nested buffers inside sequences.
            PyBufferGuard nd_guard;
            if (nd_guard.acquire(item, PyBUF_ND)) {
                if (nd_guard.view().ndim != 0) {
                    PyErr_Format(PyExc_ValueError, "%s must be one-dimensional", name);
                    return false;
                }
            } else {
                PyErr_Clear();
            }
        }
        const double value = PyFloat_AsDouble(item);
        if (value == -1.0 && PyErr_Occurred() != nullptr) {
            PyErr_Format(PyExc_TypeError, "%s must contain only real numbers", name);
            return false;
        }
        if (!std::isfinite(value)) {
            PyErr_Format(PyExc_ValueError, "%s must contain only finite real numbers", name);
            return false;
        }
        values[static_cast<std::size_t>(index)] = value;
    }
    return true;
}

bool strictly_increasing(const std::vector<double>& values) noexcept {
    for (std::size_t index = 1; index < values.size(); ++index) {
        if (!(values[index] > values[index - 1])) {
            return false;
        }
    }
    return true;
}

double safe_exp(const double exponent) noexcept {
    if (exponent < -745.0) {
        return 0.0;
    }
    if (exponent > 709.0) {
        return std::numeric_limits<double>::infinity();
    }
    return std::exp(exponent);
}

double harmonic_log_partition_impl(const std::vector<double>& frequencies_cm1,
                                   const double temperature) noexcept {
    constexpr double kHc100OverKb = (kPlanck * kLightSpeed * 100.0) / kBoltzmann;
    const double log_pref = std::log(kHc100OverKb);
    double result = 0.0;
    for (const double frequency : frequencies_cm1) {
        if (frequency <= 0.0) {
            continue;
        }
        const double theta_over_t = (kHc100OverKb * frequency) / temperature;
        if (theta_over_t <= 0.0) {
            // Subnormal ratio frequency / temperature > 0 that underflowed in direct division.
            result -= (log_pref + std::log(frequency) - std::log(temperature));
        } else if (theta_over_t <= kLn2) {
            // Machler (2012) split avoids 1 - exp(-x) cancellation for small x.
            result -= std::log(-std::expm1(-theta_over_t));
        } else {
            result -= std::log1p(-std::exp(-theta_over_t));
        }
    }
    return result;
}

double wigner_impl(const double imaginary_frequency_cm1, const double temperature) noexcept {
    const double ratio = kPlanck * kLightSpeed * 100.0 * std::abs(imaginary_frequency_cm1) /
                         (kBoltzmann * temperature);
    return 1.0 + (ratio * ratio) / 24.0;
}

// Cancellation-free integral of sqrt(max(u(t), 0)) on t in [0, 1] given s0 = sqrt(max(u0, 0))
// and s1 = sqrt(max(u1, 0)).
inline double segment_sqrt_integral(const double u0,
                                    const double s0,
                                    const double u1,
                                    const double s1) noexcept {
    if (u1 <= 0.0) {
        if (u0 > 0.0) {
            return (2.0 / 3.0) * (u0 * s0) / (u0 - u1);
        }
        return 0.0;
    }
    if (u0 >= 0.0) {
        return (2.0 / 3.0) * (u0 + s0 * s1 + u1) / (s0 + s1);
    }
    return (2.0 / 3.0) * (u1 * s1) / (u1 - u0);
}

double wkb_exponent_with_dx(const double* dx,
                            const double* potentials_j,
                            double* s_buf,
                            const std::size_t n_points,
                            const double energy_j,
                            const double prefactor) noexcept {
    std::size_t first_pos = 0;
    while (first_pos < n_points && potentials_j[first_pos] <= energy_j) {
        ++first_pos;
    }
    if (first_pos == n_points) {
        return 0.0;
    }
    std::size_t last_pos = n_points - 1;
    while (last_pos > first_pos && potentials_j[last_pos] <= energy_j) {
        --last_pos;
    }

    bool single_lobe = true;
    for (std::size_t idx = first_pos; idx <= last_pos; ++idx) {
        if (potentials_j[idx] <= energy_j) {
            single_lobe = false;
            break;
        }
    }

    if (single_lobe) {
#if PYRATE_HAS_SSE2
        const __m128d v_energy = _mm_set1_pd(energy_j);
        std::size_t idx = first_pos;
        for (; idx + 1 <= last_pos; idx += 2) {
            const __m128d v_u = _mm_sub_pd(_mm_loadu_pd(potentials_j + idx), v_energy);
            _mm_storeu_pd(s_buf + idx, _mm_sqrt_pd(v_u));
        }
        if (idx <= last_pos) {
            s_buf[idx] = std::sqrt(potentials_j[idx] - energy_j);
        }

        double boundary_unscaled = 0.0;
        if (first_pos > 0) {
            const double u0 = potentials_j[first_pos - 1] - energy_j;
            const double u1 = potentials_j[first_pos] - energy_j;
            boundary_unscaled += dx[first_pos - 1] * (u1 * s_buf[first_pos]) / (u1 - u0);
        }
        if (last_pos + 1 < n_points) {
            const double u0 = potentials_j[last_pos] - energy_j;
            const double u1 = potentials_j[last_pos + 1] - energy_j;
            boundary_unscaled += dx[last_pos] * (u0 * s_buf[last_pos]) / (u0 - u1);
        }

        __m128d vacc0 = _mm_setzero_pd();
        __m128d vacc1 = _mm_setzero_pd();
        std::size_t seg = first_pos;
        for (; seg + 3 < last_pos; seg += 4) {
            const __m128d u0_a = _mm_sub_pd(_mm_loadu_pd(potentials_j + seg), v_energy);
            const __m128d u1_a = _mm_sub_pd(_mm_loadu_pd(potentials_j + seg + 1), v_energy);
            const __m128d s0_a = _mm_loadu_pd(s_buf + seg);
            const __m128d s1_a = _mm_loadu_pd(s_buf + seg + 1);
            const __m128d num_a = _mm_add_pd(_mm_add_pd(u0_a, u1_a), _mm_mul_pd(s0_a, s1_a));
            const __m128d den_a = _mm_add_pd(s0_a, s1_a);
            vacc0 = _mm_add_pd(
                vacc0, _mm_mul_pd(_mm_loadu_pd(dx + seg), _mm_div_pd(num_a, den_a)));

            const __m128d u0_b = _mm_sub_pd(_mm_loadu_pd(potentials_j + seg + 2), v_energy);
            const __m128d u1_b = _mm_sub_pd(_mm_loadu_pd(potentials_j + seg + 3), v_energy);
            const __m128d s0_b = _mm_loadu_pd(s_buf + seg + 2);
            const __m128d s1_b = _mm_loadu_pd(s_buf + seg + 3);
            const __m128d num_b = _mm_add_pd(_mm_add_pd(u0_b, u1_b), _mm_mul_pd(s0_b, s1_b));
            const __m128d den_b = _mm_add_pd(s0_b, s1_b);
            vacc1 = _mm_add_pd(
                vacc1, _mm_mul_pd(_mm_loadu_pd(dx + seg + 2), _mm_div_pd(num_b, den_b)));
        }
        for (; seg + 1 < last_pos; seg += 2) {
            const __m128d u0 = _mm_sub_pd(_mm_loadu_pd(potentials_j + seg), v_energy);
            const __m128d u1 = _mm_sub_pd(_mm_loadu_pd(potentials_j + seg + 1), v_energy);
            const __m128d s0 = _mm_loadu_pd(s_buf + seg);
            const __m128d s1 = _mm_loadu_pd(s_buf + seg + 1);
            const __m128d num = _mm_add_pd(_mm_add_pd(u0, u1), _mm_mul_pd(s0, s1));
            const __m128d den = _mm_add_pd(s0, s1);
            vacc0 = _mm_add_pd(
                vacc0, _mm_mul_pd(_mm_loadu_pd(dx + seg), _mm_div_pd(num, den)));
        }
        const __m128d vsum = _mm_add_pd(vacc0, vacc1);
        alignas(16) double lanes[2];
        _mm_store_pd(lanes, vsum);
        double total_unscaled = boundary_unscaled + (lanes[0] + lanes[1]);
        for (; seg < last_pos; ++seg) {
            const double u0 = potentials_j[seg] - energy_j;
            const double u1 = potentials_j[seg + 1] - energy_j;
            const double s0 = s_buf[seg];
            const double s1 = s_buf[seg + 1];
            total_unscaled += dx[seg] * ((u0 + s0 * s1 + u1) / (s0 + s1));
        }
        return prefactor * (2.0 / 3.0) * total_unscaled;
#else
        for (std::size_t idx = first_pos; idx <= last_pos; ++idx) {
            s_buf[idx] = std::sqrt(potentials_j[idx] - energy_j);
        }
        double total_unscaled = 0.0;
        if (first_pos > 0) {
            const double u0 = potentials_j[first_pos - 1] - energy_j;
            const double u1 = potentials_j[first_pos] - energy_j;
            total_unscaled += dx[first_pos - 1] * (u1 * s_buf[first_pos]) / (u1 - u0);
        }
        for (std::size_t seg = first_pos; seg < last_pos; ++seg) {
            const double u0 = potentials_j[seg] - energy_j;
            const double u1 = potentials_j[seg + 1] - energy_j;
            const double s0 = s_buf[seg];
            const double s1 = s_buf[seg + 1];
            total_unscaled += dx[seg] * ((u0 + s0 * s1 + u1) / (s0 + s1));
        }
        if (last_pos + 1 < n_points) {
            const double u0 = potentials_j[last_pos] - energy_j;
            const double u1 = potentials_j[last_pos + 1] - energy_j;
            total_unscaled += dx[last_pos] * (u0 * s_buf[last_pos]) / (u0 - u1);
        }
        return prefactor * (2.0 / 3.0) * total_unscaled;
#endif
    }

    const std::size_t start = first_pos > 0 ? first_pos - 1 : 0;
    const std::size_t stop = (last_pos + 1 < n_points) ? (last_pos + 1) : (n_points - 1);
    for (std::size_t index = start; index <= stop; ++index) {
        const double u = potentials_j[index] - energy_j;
        s_buf[index] = u > 0.0 ? std::sqrt(u) : 0.0;
    }
    double acc0 = 0.0;
    double acc1 = 0.0;
    std::size_t index = start;
    for (; index + 1 < stop; index += 2) {
        const double u0 = potentials_j[index] - energy_j;
        const double u1 = potentials_j[index + 1] - energy_j;
        const double u2 = potentials_j[index + 2] - energy_j;
        acc0 += dx[index] * segment_sqrt_integral(u0, s_buf[index], u1, s_buf[index + 1]);
        acc1 += dx[index + 1] * segment_sqrt_integral(u1, s_buf[index + 1], u2, s_buf[index + 2]);
    }
    for (; index < stop; ++index) {
        const double u0 = potentials_j[index] - energy_j;
        const double u1 = potentials_j[index + 1] - energy_j;
        acc0 += dx[index] * segment_sqrt_integral(u0, s_buf[index], u1, s_buf[index + 1]);
    }
    return prefactor * (acc0 + acc1);
}

double wkb_exponent_profile_with_dx(const double* dx,
                                    const double* potentials_j,
                                    const double* two_masses_kg,
                                    double* u_buf,
                                    double* s_buf,
                                    const std::size_t n_points,
                                    const double energy_j) noexcept {
    std::size_t first_pos = 0;
    while (first_pos < n_points && potentials_j[first_pos] <= energy_j) {
        ++first_pos;
    }
    if (first_pos == n_points) {
        return 0.0;
    }
    std::size_t last_pos = n_points - 1;
    while (last_pos > first_pos && potentials_j[last_pos] <= energy_j) {
        --last_pos;
    }
    const std::size_t start = first_pos > 0 ? first_pos - 1 : 0;
    const std::size_t stop = (last_pos + 1 < n_points) ? (last_pos + 1) : (n_points - 1);

    bool single_lobe = true;
    for (std::size_t index = start; index <= stop; ++index) {
        const double u = two_masses_kg[index] * (potentials_j[index] - energy_j);
        u_buf[index] = u;
        if (index >= first_pos && index <= last_pos && u <= 0.0) {
            single_lobe = false;
        }
    }

#if PYRATE_HAS_SSE2
    if (single_lobe) {
        std::size_t idx = first_pos;
        for (; idx + 1 <= last_pos; idx += 2) {
            _mm_storeu_pd(s_buf + idx, _mm_sqrt_pd(_mm_loadu_pd(u_buf + idx)));
        }
        if (idx <= last_pos) {
            s_buf[idx] = std::sqrt(u_buf[idx]);
        }
        double boundary_unscaled = 0.0;
        if (first_pos > 0) {
            const double u0 = u_buf[first_pos - 1];
            const double u1 = u_buf[first_pos];
            boundary_unscaled += dx[first_pos - 1] * (u1 * s_buf[first_pos]) / (u1 - u0);
        }
        if (last_pos + 1 < n_points) {
            const double u0 = u_buf[last_pos];
            const double u1 = u_buf[last_pos + 1];
            boundary_unscaled += dx[last_pos] * (u0 * s_buf[last_pos]) / (u0 - u1);
        }
        __m128d vacc0 = _mm_setzero_pd();
        __m128d vacc1 = _mm_setzero_pd();
        std::size_t seg = first_pos;
        for (; seg + 3 < last_pos; seg += 4) {
            const __m128d u0_a = _mm_loadu_pd(u_buf + seg);
            const __m128d u1_a = _mm_loadu_pd(u_buf + seg + 1);
            const __m128d s0_a = _mm_loadu_pd(s_buf + seg);
            const __m128d s1_a = _mm_loadu_pd(s_buf + seg + 1);
            const __m128d num_a = _mm_add_pd(_mm_add_pd(u0_a, u1_a), _mm_mul_pd(s0_a, s1_a));
            const __m128d den_a = _mm_add_pd(s0_a, s1_a);
            vacc0 = _mm_add_pd(
                vacc0, _mm_mul_pd(_mm_loadu_pd(dx + seg), _mm_div_pd(num_a, den_a)));

            const __m128d u0_b = _mm_loadu_pd(u_buf + seg + 2);
            const __m128d u1_b = _mm_loadu_pd(u_buf + seg + 3);
            const __m128d s0_b = _mm_loadu_pd(s_buf + seg + 2);
            const __m128d s1_b = _mm_loadu_pd(s_buf + seg + 3);
            const __m128d num_b = _mm_add_pd(_mm_add_pd(u0_b, u1_b), _mm_mul_pd(s0_b, s1_b));
            const __m128d den_b = _mm_add_pd(s0_b, s1_b);
            vacc1 = _mm_add_pd(
                vacc1, _mm_mul_pd(_mm_loadu_pd(dx + seg + 2), _mm_div_pd(num_b, den_b)));
        }
        for (; seg + 1 < last_pos; seg += 2) {
            const __m128d u0 = _mm_loadu_pd(u_buf + seg);
            const __m128d u1 = _mm_loadu_pd(u_buf + seg + 1);
            const __m128d s0 = _mm_loadu_pd(s_buf + seg);
            const __m128d s1 = _mm_loadu_pd(s_buf + seg + 1);
            const __m128d num = _mm_add_pd(_mm_add_pd(u0, u1), _mm_mul_pd(s0, s1));
            const __m128d den = _mm_add_pd(s0, s1);
            vacc0 = _mm_add_pd(
                vacc0, _mm_mul_pd(_mm_loadu_pd(dx + seg), _mm_div_pd(num, den)));
        }
        const __m128d vsum = _mm_add_pd(vacc0, vacc1);
        alignas(16) double lanes[2];
        _mm_store_pd(lanes, vsum);
        double total_unscaled = boundary_unscaled + (lanes[0] + lanes[1]);
        for (; seg < last_pos; ++seg) {
            const double u0 = u_buf[seg];
            const double u1 = u_buf[seg + 1];
            const double s0 = s_buf[seg];
            const double s1 = s_buf[seg + 1];
            total_unscaled += dx[seg] * ((u0 + s0 * s1 + u1) / (s0 + s1));
        }
        return (2.0 / kHbar) * (2.0 / 3.0) * total_unscaled;
    }
#else
    (void)single_lobe;
#endif

    for (std::size_t index = start; index <= stop; ++index) {
        const double u = u_buf[index];
        s_buf[index] = u > 0.0 ? std::sqrt(u) : 0.0;
    }
    double acc0 = 0.0;
    double acc1 = 0.0;
    std::size_t index = start;
    for (; index + 1 < stop; index += 2) {
        acc0 += dx[index] *
                segment_sqrt_integral(u_buf[index], s_buf[index], u_buf[index + 1], s_buf[index + 1]);
        acc1 += dx[index + 1] *
                segment_sqrt_integral(
                    u_buf[index + 1], s_buf[index + 1], u_buf[index + 2], s_buf[index + 2]);
    }
    for (; index < stop; ++index) {
        acc0 += dx[index] *
                segment_sqrt_integral(u_buf[index], s_buf[index], u_buf[index + 1], s_buf[index + 1]);
    }
    return (2.0 / kHbar) * (acc0 + acc1);
}

double wkb_exponent_impl(const std::vector<double>& coordinates_m,
                         const std::vector<double>& potentials_j,
                         const double energy_j,
                         const double reduced_mass_kg) noexcept {
    const std::size_t n = coordinates_m.size();
    double u0 = potentials_j[0] - energy_j;
    double s0 = u0 > 0.0 ? std::sqrt(u0) : 0.0;
    double integral = 0.0;
    for (std::size_t index = 1; index < n; ++index) {
        const double dx = coordinates_m[index] - coordinates_m[index - 1];
        const double u1 = potentials_j[index] - energy_j;
        const double s1 = u1 > 0.0 ? std::sqrt(u1) : 0.0;
        integral += dx * segment_sqrt_integral(u0, s0, u1, s1);
        u0 = u1;
        s0 = s1;
    }
    return (2.0 / kHbar) * std::sqrt(2.0 * reduced_mass_kg) * integral;
}

double wkb_exponent_profile_impl(const std::vector<double>& coordinates_m,
                                 const std::vector<double>& potentials_j,
                                 const double energy_j,
                                 const std::vector<double>& effective_masses_kg) noexcept {
    const std::size_t n = coordinates_m.size();
    double u0 = 2.0 * effective_masses_kg[0] * (potentials_j[0] - energy_j);
    double s0 = u0 > 0.0 ? std::sqrt(u0) : 0.0;
    double integral = 0.0;
    for (std::size_t index = 1; index < n; ++index) {
        const double dx = coordinates_m[index] - coordinates_m[index - 1];
        const double u1 = 2.0 * effective_masses_kg[index] * (potentials_j[index] - energy_j);
        const double s1 = u1 > 0.0 ? std::sqrt(u1) : 0.0;
        integral += dx * segment_sqrt_integral(u0, s0, u1, s1);
        u0 = u1;
        s0 = s1;
    }
    return (2.0 / kHbar) * integral;
}

// Polyrate-consistent SAG/WKB Boltzmann average with Kemble uniform P(E) = 1 / (1 + exp(2*theta))
// and parabolic nonclassical reflection above the barrier (see polyhl.F:kapva and polyag.F:boltz).
template <typename ExponentFn>
double thermal_sag_integral_impl(const std::vector<double>& potentials_j,
                                 const double temperature,
                                 Py_ssize_t energy_grid_points,
                                 ExponentFn&& exponent_fn) noexcept {
    const double threshold = std::max(potentials_j.front(), potentials_j.back());
    const double vmax = *std::max_element(potentials_j.begin(), potentials_j.end());
    const double vm = vmax - threshold;
    if (vm <= 0.0) {
        return 1.0;
    }

    if (energy_grid_points % 2 != 0) {
        ++energy_grid_points;
    }
    const double beta = 1.0 / (kBoltzmann * temperature);
    const double step = vm / static_cast<double>(energy_grid_points);

    // Dimensionless factor (beta * step / 3) pulled outside the sum to prevent premature
    // beta * exp(delta - gamma) overflow when beta ~ 1e21 J^-1 at low T.
    auto unscaled_integrand = [&](const double energy) noexcept {
        const double delta = std::max(0.0, beta * (vmax - energy));
        if (delta <= 0.0) {
            return 0.0;
        }
        const double gamma = exponent_fn(energy);
        const double log_num = delta - gamma;
        const double exp_num = safe_exp(log_num);
        if (exp_num == 0.0) {
            return 0.0;
        }
        const double reflection_factor = -std::expm1(-2.0 * delta);
        const double kemble_denom = 1.0 + safe_exp(-gamma);
        return exp_num * (reflection_factor / kemble_denom);
    };

    // At E = vmax, delta == 0 so integrand(vmax) == 0 identically.
    double sum = unscaled_integrand(threshold);
    for (Py_ssize_t index = 1; index < energy_grid_points; ++index) {
        const double energy = threshold + step * static_cast<double>(index);
        sum += (index % 2 == 0 ? 2.0 : 4.0) * unscaled_integrand(energy);
    }
    return 1.0 + ((beta * step) / 3.0) * sum;
}

double thermal_wkb_impl(const std::vector<double>& coordinates_m,
                        const std::vector<double>& potentials_j,
                        const double temperature,
                        const double reduced_mass_kg,
                        const Py_ssize_t energy_grid_points) {
    const std::size_t n = coordinates_m.size();
    std::vector<double> dx(n - 1);
    for (std::size_t index = 0; index + 1 < n; ++index) {
        dx[index] = coordinates_m[index + 1] - coordinates_m[index];
    }
    std::vector<double> s_buf(n, 0.0);
    const double prefactor = (2.0 / kHbar) * std::sqrt(2.0 * reduced_mass_kg);
    const double* dx_ptr = dx.data();
    const double* pot_ptr = potentials_j.data();
    double* s_ptr = s_buf.data();
    return thermal_sag_integral_impl(
        potentials_j, temperature, energy_grid_points, [&](const double energy) noexcept {
            return wkb_exponent_with_dx(dx_ptr, pot_ptr, s_ptr, n, energy, prefactor);
        });
}

double thermal_wkb_profile_impl(const std::vector<double>& coordinates_m,
                                const std::vector<double>& potentials_j,
                                const double temperature,
                                const std::vector<double>& effective_masses_kg,
                                const Py_ssize_t energy_grid_points) {
    const std::size_t n = coordinates_m.size();
    std::vector<double> dx(n - 1);
    for (std::size_t index = 0; index + 1 < n; ++index) {
        dx[index] = coordinates_m[index + 1] - coordinates_m[index];
    }
    std::vector<double> two_masses(n);
    for (std::size_t index = 0; index < n; ++index) {
        two_masses[index] = 2.0 * effective_masses_kg[index];
    }
    std::vector<double> u_buf(n, 0.0);
    std::vector<double> s_buf(n, 0.0);
    const double* dx_ptr = dx.data();
    const double* pot_ptr = potentials_j.data();
    const double* mass_ptr = two_masses.data();
    double* u_ptr = u_buf.data();
    double* s_ptr = s_buf.data();
    return thermal_sag_integral_impl(
        potentials_j, temperature, energy_grid_points, [&](const double energy) noexcept {
            return wkb_exponent_profile_with_dx(
                dx_ptr, pot_ptr, mass_ptr, u_ptr, s_ptr, n, energy);
        });
}

double eckart_transmission_from_energies(const double e_reactant_j,
                                         const double e_product_j,
                                         const double barrier_forward_j,
                                         const double barrier_reverse_j,
                                         const double u_star) noexcept {
    if (e_reactant_j <= 0.0 || e_product_j <= 0.0) {
        return 0.0;
    }
    if (u_star <= 0.0) {
        return e_reactant_j >= barrier_forward_j ? 1.0 : 0.0;
    }
    const double inv_sqrt_sum =
        (1.0 / std::sqrt(barrier_forward_j)) + (1.0 / std::sqrt(barrier_reverse_j));
    const double pref = (4.0 * kPi / u_star) / inv_sqrt_sum;
    const double two_pi_alpha = pref * std::sqrt(e_reactant_j);
    const double two_pi_beta = pref * std::sqrt(e_product_j);
    const double a_plus = two_pi_alpha + two_pi_beta;

    const double r1 = (4.0 * barrier_forward_j) / u_star;
    const double r2 = (4.0 * barrier_reverse_j) / u_star;
    const double s_prod = r1 * r2;
    const double d_arg = s_prod - 1.0;

    if (!std::isfinite(a_plus) || !std::isfinite(d_arg)) {
        if (e_reactant_j > barrier_forward_j) {
            return 1.0;
        }
        if (e_reactant_j < barrier_forward_j) {
            return 0.0;
        }
        return 0.5;
    }

    if (d_arg >= 0.0) {
        const double two_pi_delta = kPi * std::sqrt(d_arg);
        const double scale = std::max(a_plus, two_pi_delta);
        const double factor_alpha = -std::expm1(-2.0 * two_pi_alpha);
        const double factor_beta = -std::expm1(-2.0 * two_pi_beta);
        const double num = safe_exp(a_plus - scale) * factor_alpha * factor_beta;
        const double den = safe_exp(a_plus - scale) * (1.0 + safe_exp(-2.0 * a_plus)) +
                           safe_exp(two_pi_delta - scale) * (1.0 + safe_exp(-2.0 * two_pi_delta));
        if (den <= 0.0) {
            return 0.0;
        }
        return std::clamp(num / den, 0.0, 1.0);
    }

    // d_arg < 0 (s_prod in (0, 1)): cosh(2*pi*delta) = cos(pi * sqrt(1 - s_prod)).
    if (a_plus >= 40.0) {
        const double phi = kPi * std::sqrt(-d_arg);
        const double cos_term = 2.0 * std::cos(phi);
        const double num =
            (-std::expm1(-2.0 * two_pi_alpha)) * (-std::expm1(-2.0 * two_pi_beta));
        const double den = (1.0 + safe_exp(-2.0 * a_plus)) + cos_term * safe_exp(-a_plus);
        if (den <= 0.0) {
            return 0.0;
        }
        return std::clamp(num / den, 0.0, 1.0);
    }

    // Positive sum-of-squares form avoids 0/0 cancellation when s_prod -> 0 and a_plus -> 0.
    const double sinh_a = std::sinh(two_pi_alpha);
    const double sinh_b = std::sinh(two_pi_beta);
    const double sinh_half_plus = std::sinh(0.5 * a_plus);
    const double one_minus_root = s_prod / (1.0 + std::sqrt(std::max(0.0, 1.0 - s_prod)));
    const double cos_half_phi = std::sin(0.5 * kPi * one_minus_root);
    const double num = 2.0 * sinh_a * sinh_b;
    const double den = 2.0 * (sinh_half_plus * sinh_half_plus + cos_half_phi * cos_half_phi);
    if (den <= 0.0) {
        return 0.0;
    }
    return std::clamp(num / den, 0.0, 1.0);
}

double log_eckart_transmission_from_top(const double eps_j,
                                        const double barrier_forward_j,
                                        const double barrier_reverse_j,
                                        const double u_star) noexcept {
    const double e_reactant_j = barrier_forward_j + eps_j;
    const double e_product_j = barrier_reverse_j + eps_j;
    if (e_reactant_j <= 0.0 || e_product_j <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (u_star <= 0.0) {
        return eps_j >= 0.0 ? 0.0 : -std::numeric_limits<double>::infinity();
    }
    const double inv_sqrt_sum =
        (1.0 / std::sqrt(barrier_forward_j)) + (1.0 / std::sqrt(barrier_reverse_j));
    const double pref = (4.0 * kPi / u_star) / inv_sqrt_sum;
    const double two_pi_alpha = pref * std::sqrt(e_reactant_j);
    const double two_pi_beta = pref * std::sqrt(e_product_j);
    const double a_plus = two_pi_alpha + two_pi_beta;

    const double r1 = (4.0 * barrier_forward_j) / u_star;
    const double r2 = (4.0 * barrier_reverse_j) / u_star;
    const double s_prod = r1 * r2;
    const double d_arg = s_prod - 1.0;

    if (!std::isfinite(a_plus) || !std::isfinite(d_arg)) {
        if (eps_j > 0.0) {
            return 0.0;
        }
        if (eps_j < 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        return -kLn2;
    }

    if (d_arg >= 0.0) {
        const double factor_alpha = -std::expm1(-2.0 * two_pi_alpha);
        const double factor_beta = -std::expm1(-2.0 * two_pi_beta);
        if (factor_alpha <= 0.0 || factor_beta <= 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        const double two_pi_delta = kPi * std::sqrt(d_arg);
        const double scale = std::max(a_plus, two_pi_delta);
        const double den = safe_exp(a_plus - scale) * (1.0 + safe_exp(-2.0 * a_plus)) +
                           safe_exp(two_pi_delta - scale) * (1.0 + safe_exp(-2.0 * two_pi_delta));
        const double log_p =
            (a_plus - scale) + std::log(factor_alpha) + std::log(factor_beta) - std::log(den);
        return std::min(0.0, log_p);
    }

    const double p = eckart_transmission_from_energies(
        e_reactant_j, e_product_j, barrier_forward_j, barrier_reverse_j, u_star);
    return p > 0.0 ? std::log(p) : -std::numeric_limits<double>::infinity();
}

double eckart_transmission_impl(const double energy_j,
                                const double barrier_forward_j,
                                const double barrier_reverse_j,
                                const double imaginary_frequency_cm1) noexcept {
    if (barrier_forward_j <= 0.0 || barrier_reverse_j <= 0.0) {
        const double threshold = std::max(0.0, barrier_forward_j - barrier_reverse_j);
        return energy_j >= threshold ? 1.0 : 0.0;
    }
    const double threshold = std::max(0.0, barrier_forward_j - barrier_reverse_j);
    if (energy_j <= threshold) {
        return 0.0;
    }
    const double u_star = kPlanck * kLightSpeed * 100.0 * std::abs(imaginary_frequency_cm1);
    if (u_star <= 0.0) {
        return energy_j >= barrier_forward_j ? 1.0 : 0.0;
    }
    const double e_product_j = std::max(0.0, energy_j - barrier_forward_j + barrier_reverse_j);
    return eckart_transmission_from_energies(
        energy_j, e_product_j, barrier_forward_j, barrier_reverse_j, u_star);
}

double thermal_eckart_impl(const double barrier_forward_j,
                           const double barrier_reverse_j,
                           const double imaginary_frequency_cm1,
                           const double temperature,
                           Py_ssize_t energy_grid_points) noexcept {
    const double vm = std::min(barrier_forward_j, barrier_reverse_j);
    const double abs_freq = std::abs(imaginary_frequency_cm1);
    if (vm <= 0.0 || abs_freq <= 0.0) {
        return 1.0;
    }
    if (energy_grid_points % 2 != 0) {
        ++energy_grid_points;
    }

    const double kt = kBoltzmann * temperature;
    const double beta = 1.0 / kt;
    const double u_star = kPlanck * kLightSpeed * 100.0 * abs_freq;

    // Parameterize by offset eps = E - V1 in [-vm, +16*k_B*T] relative to the barrier top.
    // Splitting at the barrier top (eps = 0) and resolving the quantum/thermal boundary
    // layer [-w_minus, 0] and [0, +w_plus] guarantees accuracy even when V1 >> k_B*T >= u_star,
    // while keeping exact (V1 <-> V2) microscopic-reversibility symmetry.
    const double band = 8.0 * std::min(kt, u_star);
    const double w_minus = std::min(vm, band);
    const double eps_upper = 16.0 * kt;
    const double w_plus = std::min(eps_upper, band);

    auto unscaled_integrand = [&](const double eps) noexcept {
        const double log_p = log_eckart_transmission_from_top(
            eps, barrier_forward_j, barrier_reverse_j, u_star);
        if (!std::isfinite(log_p)) {
            return 0.0;
        }
        return safe_exp(log_p - beta * eps);
    };

    auto simpson_segment = [&](const double a, const double b, Py_ssize_t panels) noexcept {
        if (!(b > a)) {
            return 0.0;
        }
        if (panels < 2) {
            panels = 2;
        } else if (panels % 2 != 0) {
            ++panels;
        }
        const double h = (b - a) / static_cast<double>(panels);
        double total = unscaled_integrand(a) + unscaled_integrand(b);
        for (Py_ssize_t idx = 1; idx < panels; ++idx) {
            const double eps = a + h * static_cast<double>(idx);
            total += (idx % 2 == 0 ? 2.0 : 4.0) * unscaled_integrand(eps);
        }
        return ((beta * h) / 3.0) * total;
    };

    const Py_ssize_t band_panels = std::max<Py_ssize_t>(64, energy_grid_points / 4);
    const Py_ssize_t upper_panels = std::max<Py_ssize_t>(64, energy_grid_points / 2);

    double integral = 0.0;
    if (vm > w_minus) {
        integral += simpson_segment(-vm, -w_minus, energy_grid_points);
    }
    integral += simpson_segment(-w_minus, 0.0,
                                vm > w_minus ? band_panels : energy_grid_points);
    integral += simpson_segment(0.0, w_plus,
                                eps_upper > w_plus ? band_panels : upper_panels);
    if (eps_upper > w_plus) {
        integral += simpson_segment(w_plus, eps_upper, upper_panels);
    }
    return integral + std::exp(-16.0);
}

bool solve_small_linear_system(std::array<std::array<double, 5>, 5>& matrix,
                               std::array<double, 5>& rhs,
                               const std::size_t n) noexcept {
    for (std::size_t pivot = 0; pivot < n; ++pivot) {
        std::size_t best = pivot;
        for (std::size_t row = pivot + 1; row < n; ++row) {
            if (std::abs(matrix[row][pivot]) > std::abs(matrix[best][pivot])) {
                best = row;
            }
        }
        if (std::abs(matrix[best][pivot]) < 1.0e-14) {
            return false;
        }
        if (best != pivot) {
            std::swap(matrix[best], matrix[pivot]);
            std::swap(rhs[best], rhs[pivot]);
        }
        const double diagonal = matrix[pivot][pivot];
        for (std::size_t column = pivot; column < n; ++column) {
            matrix[pivot][column] /= diagonal;
        }
        rhs[pivot] /= diagonal;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == pivot) {
                continue;
            }
            const double factor = matrix[row][pivot];
            for (std::size_t column = pivot; column < n; ++column) {
                matrix[row][column] -= factor * matrix[pivot][column];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    return true;
}

inline double polynomial_value_small(const std::array<double, 5>& coefficients,
                                     const std::size_t count,
                                     const double x) noexcept {
    double result = 0.0;
    for (std::size_t idx = count; idx > 0; --idx) {
        result = result * x + coefficients[idx - 1];
    }
    return result;
}

inline double polynomial_derivative_small(const std::array<double, 5>& coefficients,
                                          const std::size_t count,
                                          const double x) noexcept {
    if (count <= 1) {
        return 0.0;
    }
    double result = 0.0;
    for (std::size_t degree = count - 1; degree > 0; --degree) {
        result = result * x + static_cast<double>(degree) * coefficients[degree];
    }
    return result;
}

struct RefinedExtremum {
    double x;
    double y;
    std::size_t sample_index;
    std::size_t fit_points;
};

RefinedExtremum refine_maximum_impl(const std::vector<double>& x,
                                    const std::vector<double>& y) noexcept {
    const auto maximum_iterator = std::max_element(y.begin(), y.end());
    const auto maximum_index =
        static_cast<std::size_t>(std::distance(y.begin(), maximum_iterator));
    if (x.size() < 3 || maximum_index == 0 || maximum_index + 1 == x.size()) {
        return {x[maximum_index], y[maximum_index], maximum_index, 1};
    }

    // Match Polyrate FITMAX (polyag.F:1864): use 5-point quartic fit when at least two
    // points exist on both sides of the maximum, otherwise use 3-point parabolic fit.
    const bool can_use_five = (x.size() >= 5 && maximum_index > 1 && maximum_index + 2 < x.size());
    const std::size_t count = can_use_five ? 5 : 3;
    const std::size_t start = maximum_index - count / 2;

    const double center = x[maximum_index];
    const double scale =
        std::max(std::abs(x[start] - center), std::abs(x[start + count - 1] - center));
    if (scale <= 0.0) {
        return {x[maximum_index], y[maximum_index], maximum_index, 1};
    }

    std::array<std::array<double, 5>, 5> matrix{};
    std::array<double, 5> coefficients{};
    for (std::size_t row = 0; row < count; ++row) {
        const double t = (x[start + row] - center) / scale;
        double power = 1.0;
        for (std::size_t column = 0; column < count; ++column) {
            matrix[row][column] = power;
            power *= t;
        }
        coefficients[row] = y[start + row];
    }
    if (!solve_small_linear_system(matrix, coefficients, count)) {
        return {x[maximum_index], y[maximum_index], maximum_index, 1};
    }

    const double lower = (x[start] - center) / scale;
    const double upper = (x[start + count - 1] - center) / scale;
    double best_t = 0.0;
    double best_y = polynomial_value_small(coefficients, count, best_t);

    auto consider = [&](const double candidate) noexcept {
        if (candidate < lower || candidate > upper) {
            return;
        }
        const double value = polynomial_value_small(coefficients, count, candidate);
        if (std::isfinite(value) && value > best_y) {
            best_y = value;
            best_t = candidate;
        }
    };

    consider(lower);
    consider(upper);

    if (count == 3) {
        const double c2 = coefficients[2];
        if (std::abs(2.0 * c2) > 0.0) {
            const double root = -coefficients[1] / (2.0 * c2);
            if (std::isfinite(root)) {
                consider(root);
            }
        }
    } else {
        // For a quartic p(t), p''(t) = 2*c2 + 6*c3*t + 12*c4*t^2 is quadratic.
        // Its <= 2 real roots partition [lower, upper] into <= 3 intervals on each of
        // which p'(t) is strictly monotonic, guaranteeing no root of p'(t) can be missed.
        std::array<double, 4> bounds{};
        std::size_t n_bounds = 0;
        bounds[n_bounds++] = lower;

        const double a = 6.0 * coefficients[4];
        const double b = 3.0 * coefficients[3];
        const double c = coefficients[2];
        std::array<double, 2> infl{};
        std::size_t n_infl = 0;
        if (std::abs(a) <= 1.0e-30) {
            if (std::abs(b) > 1.0e-30) {
                const double r = -c / b;
                if (std::isfinite(r) && r > lower && r < upper) {
                    infl[n_infl++] = r;
                }
            }
        } else {
            const double disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                const double sqrt_disc = std::sqrt(disc);
                const double q = -0.5 * (b + std::copysign(sqrt_disc, b));
                if (std::abs(q) > 0.0) {
                    const double r1 = q / a;
                    const double r2 = c / q;
                    if (std::isfinite(r1) && r1 > lower && r1 < upper) {
                        infl[n_infl++] = r1;
                    }
                    if (std::isfinite(r2) && r2 > lower && r2 < upper) {
                        infl[n_infl++] = r2;
                    }
                } else {
                    const double r = -b / (2.0 * a);
                    if (std::isfinite(r) && r > lower && r < upper) {
                        infl[n_infl++] = r;
                    }
                }
            }
        }
        if (n_infl == 2 && infl[1] < infl[0]) {
            std::swap(infl[0], infl[1]);
        }
        for (std::size_t i = 0; i < n_infl; ++i) {
            consider(infl[i]);
            if (infl[i] > bounds[n_bounds - 1]) {
                bounds[n_bounds++] = infl[i];
            }
        }
        if (upper > bounds[n_bounds - 1]) {
            bounds[n_bounds++] = upper;
        }

        for (std::size_t seg = 0; seg + 1 < n_bounds; ++seg) {
            double left = bounds[seg];
            double right = bounds[seg + 1];
            double f_left = polynomial_derivative_small(coefficients, count, left);
            const double f_right = polynomial_derivative_small(coefficients, count, right);
            if (f_left == 0.0) {
                consider(left);
            }
            if (f_right == 0.0) {
                consider(right);
            }
            if ((f_left > 0.0 && f_right < 0.0) || (f_left < 0.0 && f_right > 0.0)) {
                for (int iteration = 0; iteration < 64; ++iteration) {
                    const double mid = 0.5 * (left + right);
                    const double f_mid = polynomial_derivative_small(coefficients, count, mid);
                    if (f_mid == 0.0) {
                        left = right = mid;
                        break;
                    }
                    if ((f_left > 0.0 && f_mid < 0.0) || (f_left < 0.0 && f_mid > 0.0)) {
                        right = mid;
                    } else {
                        left = mid;
                        f_left = f_mid;
                    }
                }
                consider(0.5 * (left + right));
            }
        }
    }

    // Guard against an oscillatory polynomial overshooting by an unreasonable amount.
    double local_min = y[start];
    double local_max = y[start];
    for (std::size_t idx = 1; idx < count; ++idx) {
        local_min = std::min(local_min, y[start + idx]);
        local_max = std::max(local_max, y[start + idx]);
    }
    const double local_span = local_max - local_min;
    if (!std::isfinite(best_y) || best_y > y[maximum_index] + 2.0 * std::max(1.0, local_span)) {
        return {x[maximum_index], y[maximum_index], maximum_index, 1};
    }
    return {center + scale * best_t, best_y, maximum_index, count};
}

void beyer_swinehart_impl(const std::vector<double>& frequencies,
                          const double grain_cm1,
                          double* density,
                          const std::size_t count) noexcept {
    std::fill_n(density, count, 0.0);
    density[0] = 1.0;
    const auto max_grain = static_cast<double>(count);
    for (const double frequency : frequencies) {
        if (frequency <= 0.0) {
            continue;
        }
        const double ratio = frequency / grain_cm1;
        if (!(ratio < max_grain)) {
            continue;
        }
        const double rounded = std::round(ratio);
        if (!(rounded < max_grain)) {
            continue;
        }
        const std::size_t step =
            rounded >= 1.0 ? static_cast<std::size_t>(rounded) : std::size_t{1};
        for (std::size_t index = step; index < count; ++index) {
            density[index] += density[index - step];
        }
    }
}

int convert_real_no_bool(PyObject* obj, void* addr) {
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected a real number, not bool");
        return 0;
    }
    const double val = PyFloat_AsDouble(obj);
    if (val == -1.0 && PyErr_Occurred() != nullptr) {
        return 0;
    }
    *static_cast<double*>(addr) = val;
    return 1;
}

int convert_ssize_no_bool(PyObject* obj, void* addr) {
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer, not bool");
        return 0;
    }
    const Py_ssize_t val = PyNumber_AsSsize_t(obj, PyExc_OverflowError);
    if (val == -1 && PyErr_Occurred() != nullptr) {
        return 0;
    }
    *static_cast<Py_ssize_t*>(addr) = val;
    return 1;
}

PyObject* py_harmonic_log_partition(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* sequence = nullptr;
        double temperature = 0.0;
        if (!PyArg_ParseTuple(args, "OO&:harmonic_log_partition", &sequence,
                              convert_real_no_bool, &temperature)) {
            return nullptr;
        }
        if (!std::isfinite(temperature) || temperature <= 0.0) {
            PyErr_SetString(PyExc_ValueError, "temperature must be positive");
            return nullptr;
        }
        std::vector<double> frequencies;
        if (!extract_double_vector(sequence, frequencies, "frequencies_cm1")) {
            return nullptr;
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = harmonic_log_partition_impl(frequencies, temperature);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_wigner_kappa(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        double frequency = 0.0;
        double temperature = 0.0;
        if (!PyArg_ParseTuple(args, "O&O&:wigner_kappa", convert_real_no_bool, &frequency,
                              convert_real_no_bool, &temperature)) {
            return nullptr;
        }
        if (!std::isfinite(frequency)) {
            PyErr_SetString(PyExc_ValueError, "imaginary_frequency_cm1 must be finite");
            return nullptr;
        }
        if (!std::isfinite(temperature) || temperature <= 0.0) {
            PyErr_SetString(PyExc_ValueError, "temperature must be positive");
            return nullptr;
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = wigner_impl(frequency, temperature);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_refine_maximum(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* x_object = nullptr;
        PyObject* y_object = nullptr;
        if (!PyArg_ParseTuple(args, "OO:refine_maximum", &x_object, &y_object)) {
            return nullptr;
        }
        std::vector<double> x;
        std::vector<double> y;
        if (!extract_double_vector(x_object, x, "x") || !extract_double_vector(y_object, y, "y")) {
            return nullptr;
        }
        if (x.size() != y.size() || x.empty()) {
            PyErr_SetString(PyExc_ValueError, "x and y must have equal, non-zero length");
            return nullptr;
        }
        if (!strictly_increasing(x)) {
            PyErr_SetString(PyExc_ValueError, "x must be strictly increasing");
            return nullptr;
        }
        RefinedExtremum result{};
        {
            GilRelease nogil;
            result = refine_maximum_impl(x, y);
        }
        return Py_BuildValue("ddnn", result.x, result.y,
                             static_cast<Py_ssize_t>(result.sample_index),
                             static_cast<Py_ssize_t>(result.fit_points));
    });
}

PyObject* py_wkb_exponent(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* coordinate_object = nullptr;
        PyObject* potential_object = nullptr;
        double energy = 0.0;
        double reduced_mass = 0.0;
        if (!PyArg_ParseTuple(args, "OOO&O&:wkb_exponent", &coordinate_object, &potential_object,
                              convert_real_no_bool, &energy, convert_real_no_bool,
                              &reduced_mass)) {
            return nullptr;
        }
        if (!std::isfinite(energy)) {
            PyErr_SetString(PyExc_ValueError, "energy must be finite");
            return nullptr;
        }
        if (!std::isfinite(reduced_mass) || reduced_mass <= 0.0) {
            PyErr_SetString(PyExc_ValueError, "reduced mass must be positive");
            return nullptr;
        }
        std::vector<double> coordinates;
        std::vector<double> potentials;
        if (!extract_double_vector(coordinate_object, coordinates, "coordinates_m") ||
            !extract_double_vector(potential_object, potentials, "potentials_j")) {
            return nullptr;
        }
        if (coordinates.size() != potentials.size() || coordinates.size() < 2) {
            PyErr_SetString(PyExc_ValueError,
                            "coordinates and potentials require matching lengths of at least 2");
            return nullptr;
        }
        if (!strictly_increasing(coordinates)) {
            PyErr_SetString(PyExc_ValueError, "coordinates must be strictly increasing");
            return nullptr;
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = wkb_exponent_impl(coordinates, potentials, energy, reduced_mass);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_wkb_exponent_profile(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* coordinate_object = nullptr;
        PyObject* potential_object = nullptr;
        double energy = 0.0;
        PyObject* mass_object = nullptr;
        if (!PyArg_ParseTuple(args, "OOO&O:wkb_exponent_profile", &coordinate_object,
                              &potential_object, convert_real_no_bool, &energy, &mass_object)) {
            return nullptr;
        }
        if (!std::isfinite(energy)) {
            PyErr_SetString(PyExc_ValueError, "energy must be finite");
            return nullptr;
        }
        std::vector<double> coordinates;
        std::vector<double> potentials;
        std::vector<double> effective_masses;
        if (!extract_double_vector(coordinate_object, coordinates, "coordinates_m") ||
            !extract_double_vector(potential_object, potentials, "potentials_j") ||
            !extract_double_vector(mass_object, effective_masses, "effective_masses_kg")) {
            return nullptr;
        }
        if (coordinates.size() != potentials.size() ||
            coordinates.size() != effective_masses.size() || coordinates.size() < 2) {
            PyErr_SetString(
                PyExc_ValueError,
                "coordinates, potentials, and effective_masses require matching lengths >= 2");
            return nullptr;
        }
        if (!strictly_increasing(coordinates)) {
            PyErr_SetString(PyExc_ValueError, "coordinates must be strictly increasing");
            return nullptr;
        }
        for (const double m : effective_masses) {
            if (m <= 0.0) {
                PyErr_SetString(PyExc_ValueError, "effective masses must be positive");
                return nullptr;
            }
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = wkb_exponent_profile_impl(coordinates, potentials, energy, effective_masses);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_thermal_wkb_kappa(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* coordinate_object = nullptr;
        PyObject* potential_object = nullptr;
        double temperature = 0.0;
        double reduced_mass = 0.0;
        Py_ssize_t energy_grid_points = 400;
        if (!PyArg_ParseTuple(args, "OOO&O&|O&:thermal_wkb_kappa", &coordinate_object,
                              &potential_object, convert_real_no_bool, &temperature,
                              convert_real_no_bool, &reduced_mass, convert_ssize_no_bool,
                              &energy_grid_points)) {
            return nullptr;
        }
        if (!std::isfinite(temperature) || temperature <= 0.0 ||
            !std::isfinite(reduced_mass) || reduced_mass <= 0.0) {
            PyErr_SetString(PyExc_ValueError, "temperature and reduced mass must be positive");
            return nullptr;
        }
        if (energy_grid_points < kMinEnergyGridPoints ||
            energy_grid_points > kMaxEnergyGridPoints) {
            PyErr_SetString(PyExc_ValueError,
                            "energy_grid_points must be between 20 and 10000000");
            return nullptr;
        }
        std::vector<double> coordinates;
        std::vector<double> potentials;
        if (!extract_double_vector(coordinate_object, coordinates, "coordinates_m") ||
            !extract_double_vector(potential_object, potentials, "potentials_j")) {
            return nullptr;
        }
        if (coordinates.size() != potentials.size() || coordinates.size() < 3) {
            PyErr_SetString(PyExc_ValueError,
                            "coordinates and potentials require matching lengths of at least 3");
            return nullptr;
        }
        if (!strictly_increasing(coordinates)) {
            PyErr_SetString(PyExc_ValueError, "coordinates must be strictly increasing");
            return nullptr;
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = thermal_wkb_impl(
                coordinates, potentials, temperature, reduced_mass, energy_grid_points);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_thermal_wkb_profile_kappa(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* coordinate_object = nullptr;
        PyObject* potential_object = nullptr;
        double temperature = 0.0;
        PyObject* mass_object = nullptr;
        Py_ssize_t energy_grid_points = 400;
        if (!PyArg_ParseTuple(args, "OOO&O|O&:thermal_wkb_profile_kappa", &coordinate_object,
                              &potential_object, convert_real_no_bool, &temperature, &mass_object,
                              convert_ssize_no_bool, &energy_grid_points)) {
            return nullptr;
        }
        if (!std::isfinite(temperature) || temperature <= 0.0) {
            PyErr_SetString(PyExc_ValueError, "temperature must be positive");
            return nullptr;
        }
        if (energy_grid_points < kMinEnergyGridPoints ||
            energy_grid_points > kMaxEnergyGridPoints) {
            PyErr_SetString(PyExc_ValueError,
                            "energy_grid_points must be between 20 and 10000000");
            return nullptr;
        }
        std::vector<double> coordinates;
        std::vector<double> potentials;
        std::vector<double> effective_masses;
        if (!extract_double_vector(coordinate_object, coordinates, "coordinates_m") ||
            !extract_double_vector(potential_object, potentials, "potentials_j") ||
            !extract_double_vector(mass_object, effective_masses, "effective_masses_kg")) {
            return nullptr;
        }
        if (coordinates.size() != potentials.size() ||
            coordinates.size() != effective_masses.size() || coordinates.size() < 3) {
            PyErr_SetString(
                PyExc_ValueError,
                "coordinates, potentials, and effective_masses require matching lengths >= 3");
            return nullptr;
        }
        if (!strictly_increasing(coordinates)) {
            PyErr_SetString(PyExc_ValueError, "coordinates must be strictly increasing");
            return nullptr;
        }
        for (const double m : effective_masses) {
            if (m <= 0.0) {
                PyErr_SetString(PyExc_ValueError, "effective masses must be positive");
                return nullptr;
            }
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = thermal_wkb_profile_impl(
                coordinates, potentials, temperature, effective_masses, energy_grid_points);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_eckart_transmission(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        double energy = 0.0;
        double barrier_forward = 0.0;
        double barrier_reverse = 0.0;
        double imag_freq = 0.0;
        if (!PyArg_ParseTuple(args, "O&O&O&O&:eckart_transmission", convert_real_no_bool, &energy,
                              convert_real_no_bool, &barrier_forward, convert_real_no_bool,
                              &barrier_reverse, convert_real_no_bool, &imag_freq)) {
            return nullptr;
        }
        if (!std::isfinite(energy) || !std::isfinite(barrier_forward) ||
            !std::isfinite(barrier_reverse) || !std::isfinite(imag_freq)) {
            PyErr_SetString(PyExc_ValueError, "eckart_transmission arguments must be finite");
            return nullptr;
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = eckart_transmission_impl(energy, barrier_forward, barrier_reverse, imag_freq);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_thermal_eckart_kappa(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        double barrier_forward = 0.0;
        double barrier_reverse = 0.0;
        double imag_freq = 0.0;
        double temperature = 0.0;
        Py_ssize_t energy_grid_points = 400;
        if (!PyArg_ParseTuple(args, "O&O&O&O&|O&:thermal_eckart_kappa", convert_real_no_bool,
                              &barrier_forward, convert_real_no_bool, &barrier_reverse,
                              convert_real_no_bool, &imag_freq, convert_real_no_bool, &temperature,
                              convert_ssize_no_bool, &energy_grid_points)) {
            return nullptr;
        }
        if (!std::isfinite(barrier_forward) || !std::isfinite(barrier_reverse) ||
            !std::isfinite(imag_freq) || !std::isfinite(temperature)) {
            PyErr_SetString(PyExc_ValueError, "thermal_eckart_kappa arguments must be finite");
            return nullptr;
        }
        if (temperature <= 0.0) {
            PyErr_SetString(PyExc_ValueError, "temperature must be positive");
            return nullptr;
        }
        if (energy_grid_points < kMinEnergyGridPoints ||
            energy_grid_points > kMaxEnergyGridPoints) {
            PyErr_SetString(PyExc_ValueError,
                            "energy_grid_points must be between 20 and 10000000");
            return nullptr;
        }
        double result = 0.0;
        {
            GilRelease nogil;
            result = thermal_eckart_impl(
                barrier_forward, barrier_reverse, imag_freq, temperature, energy_grid_points);
        }
        return PyFloat_FromDouble(result);
    });
}

PyObject* py_beyer_swinehart(PyObject* /*self*/, PyObject* args) {
    return run_safely([&]() -> PyObject* {
        PyObject* frequency_object = nullptr;
        double grain_cm1 = 0.0;
        Py_ssize_t grain_count = 0;
        PyObject* out_object = nullptr;
        if (!PyArg_ParseTuple(args, "OO&O&|O:beyer_swinehart", &frequency_object,
                              convert_real_no_bool, &grain_cm1, convert_ssize_no_bool,
                              &grain_count, &out_object)) {
            return nullptr;
        }
        if (!std::isfinite(grain_cm1) || grain_cm1 <= 0.0 || grain_count <= 0) {
            PyErr_SetString(PyExc_ValueError, "grain_cm1 and grain_count must be positive");
            return nullptr;
        }
        if (grain_count > kMaxBeyerSwinehartGrains) {
            PyErr_SetString(PyExc_ValueError, "grain_count exceeds maximum supported limit");
            return nullptr;
        }
        std::vector<double> frequencies;
        if (!extract_double_vector(frequency_object, frequencies, "frequencies_cm1")) {
            return nullptr;
        }

        const auto count = static_cast<std::size_t>(grain_count);
        if (out_object != nullptr && out_object != Py_None) {
            PyBufferGuard out_guard;
            if (!out_guard.acquire(out_object, PyBUF_WRITABLE | PyBUF_FORMAT | PyBUF_STRIDES)) {
                return nullptr;
            }
            const Py_buffer& out_view = out_guard.view();
            if (out_view.itemsize != static_cast<Py_ssize_t>(sizeof(double)) ||
                !is_native_double_format(out_view.format)) {
                PyErr_SetString(PyExc_TypeError,
                                "out buffer must have native writable float64 ('d') dtype");
                return nullptr;
            }
            if (out_view.ndim != 1 || out_view.shape == nullptr ||
                out_view.shape[0] != grain_count) {
                PyErr_SetString(PyExc_ValueError,
                                "out buffer must be 1-D with length equal to grain_count");
                return nullptr;
            }
            if (PyBuffer_IsContiguous(&out_view, 'C') == 0 || out_view.buf == nullptr) {
                PyErr_SetString(PyExc_ValueError, "out buffer must be C-contiguous");
                return nullptr;
            }
            auto* out_ptr = static_cast<double*>(out_view.buf);
            {
                GilRelease nogil;
                beyer_swinehart_impl(frequencies, grain_cm1, out_ptr, count);
            }
            Py_INCREF(out_object);
            return out_object;
        }

        std::vector<double> density(count, 0.0);
        {
            GilRelease nogil;
            beyer_swinehart_impl(frequencies, grain_cm1, density.data(), count);
        }

        PyObjectRef result(PyList_New(grain_count));
        if (!result) {
            return nullptr;
        }
        for (Py_ssize_t index = 0; index < grain_count; ++index) {
            PyObjectRef value(PyFloat_FromDouble(density[static_cast<std::size_t>(index)]));
            if (!value) {
                return nullptr;
            }
            PyList_SET_ITEM(result.get(), index, value.release());
        }
        return result.release();
    });
}

PyObject* py_native_version(PyObject* /*self*/, PyObject* /*args*/) {
    return PyUnicode_FromString("pyrate-cpp-0.2");
}

PyMethodDef module_methods[] = {
    {"harmonic_log_partition", py_harmonic_log_partition, METH_VARARGS,
     "Return the harmonic-oscillator log partition function."},
    {"wigner_kappa", py_wigner_kappa, METH_VARARGS,
     "Return the Wigner tunneling correction."},
    {"refine_maximum", py_refine_maximum, METH_VARARGS,
     "Refine a sampled maximum using up to five local points."},
    {"wkb_exponent", py_wkb_exponent, METH_VARARGS,
     "Return the dimensionless WKB transmission exponent."},
    {"wkb_exponent_profile", py_wkb_exponent_profile, METH_VARARGS,
     "Return the dimensionless WKB/SCT transmission exponent for variable effective mass."},
    {"thermal_wkb_kappa", py_thermal_wkb_kappa, METH_VARARGS,
     "Return a canonical one-dimensional WKB/ZCT transmission correction."},
    {"thermal_wkb_profile_kappa", py_thermal_wkb_profile_kappa, METH_VARARGS,
     "Return a canonical SCT/variable-mass WKB transmission correction."},
    {"eckart_transmission", py_eckart_transmission, METH_VARARGS,
     "Return the analytical Eckart barrier transmission probability."},
    {"thermal_eckart_kappa", py_thermal_eckart_kappa, METH_VARARGS,
     "Return the canonical thermal Eckart transmission coefficient."},
    {"beyer_swinehart", py_beyer_swinehart, METH_VARARGS,
     "Return a vibrational density-of-states grain array."},
    {"native_version", py_native_version, METH_NOARGS,
     "Return the native-kernel ABI version."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT,
    "_kernels",
    "Native numerical kernels for PyRate.",
    -1,
    module_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__kernels() {
    return PyModule_Create(&module_definition);
}
