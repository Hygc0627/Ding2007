#include "WENO5.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

void expect(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

double periodicSin(double x, double L) {
  return std::sin(2.0 * pi * x / L);
}

double periodicSinCellAverage(int index, int n, double L) {
  int wrapped = index % n;
  if (wrapped < 0) {
    wrapped += n;
  }
  const double dx = L / static_cast<double>(n);
  const double x = (static_cast<double>(wrapped) + 0.5) * dx;
  const double half_kdx = pi * dx / L;
  return periodicSin(x, L) * std::sin(half_kdx) / half_kdx;
}

double leftReconstructionError(int n) {
  const double L = 1.0;
  const double dx = L / static_cast<double>(n);
  double sum = 0.0;
  for (int face_i = 0; face_i < n; ++face_i) {
    const int i = face_i - 1;
    const auto q = [&](int index) { return periodicSinCellAverage(index, n, L); };
    const double reconstructed =
        ding2007::weno5LeftFace(q(i - 2), q(i - 1), q(i), q(i + 1), q(i + 2));
    const double exact = periodicSin(static_cast<double>(face_i) * dx, L);
    const double error = reconstructed - exact;
    sum += error * error;
  }
  return std::sqrt(sum / static_cast<double>(n));
}

double rightReconstructionError(int n) {
  const double L = 1.0;
  const double dx = L / static_cast<double>(n);
  double sum = 0.0;
  for (int face_i = 0; face_i < n; ++face_i) {
    const int i = face_i - 1;
    const auto q = [&](int index) { return periodicSinCellAverage(index, n, L); };
    const double reconstructed =
        ding2007::weno5RightFace(q(i - 1), q(i), q(i + 1), q(i + 2), q(i + 3));
    const double exact = periodicSin(static_cast<double>(face_i) * dx, L);
    const double error = reconstructed - exact;
    sum += error * error;
  }
  return std::sqrt(sum / static_cast<double>(n));
}

double observedOrder(double coarse, double fine) {
  return std::log(coarse / fine) / std::log(2.0);
}

void testConstantPreservation() {
  const double value = 0.375;
  expect(std::abs(ding2007::weno5LeftFace(value, value, value, value, value) -
                  value) < 1.0e-14,
         "weno5LeftFace did not preserve a constant");
  expect(std::abs(ding2007::weno5RightFace(value, value, value, value, value) -
                  value) < 1.0e-14,
         "weno5RightFace did not preserve a constant");
}

void testSmoothPeriodicFifthOrder() {
  const double left32 = leftReconstructionError(32);
  const double left64 = leftReconstructionError(64);
  const double left_order = observedOrder(left32, left64);

  const double right32 = rightReconstructionError(32);
  const double right64 = rightReconstructionError(64);
  const double right_order = observedOrder(right32, right64);

  std::cout << std::setprecision(8)
            << "WENO5 left periodic sin L2: n32=" << left32
            << " n64=" << left64 << " order=" << left_order << '\n'
            << "WENO5 right periodic sin L2: n32=" << right32
            << " n64=" << right64 << " order=" << right_order << '\n';

  expect(left_order > 4.7, "weno5LeftFace is not approximately fifth order");
  expect(right_order > 4.7, "weno5RightFace is not approximately fifth order");
}

void testRightIsReversedLeft() {
  const double qm1 = -0.4;
  const double q0 = 0.1;
  const double qp1 = 0.7;
  const double qp2 = -0.2;
  const double qp3 = 0.5;
  const double right = ding2007::weno5RightFace(qm1, q0, qp1, qp2, qp3);
  const double reversed_left = ding2007::weno5LeftFace(qp3, qp2, qp1, q0, qm1);
  expect(std::abs(right - reversed_left) < 1.0e-15,
         "weno5RightFace does not match reversed left reconstruction");
}

} // namespace

int main() {
  try {
    testConstantPreservation();
    testSmoothPeriodicFifthOrder();
    testRightIsReversedLeft();
  } catch (const std::exception &ex) {
    std::cerr << "test_weno5 exception: " << ex.what() << '\n';
    return 1;
  }
  return 0;
}
