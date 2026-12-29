// Fixture for tools/lint/r9_enforcement.py -- `bad_switch` must fire (no
// __trap() default, no R9-CASES marker); `ok_switch` must not (both present).
__device__ int bad_switch(int kind) {
  switch (kind) {  // EXPECT-FINDING
    case 0:
      return 1;
    case 1:
      return 2;
    default:
      return 3;
  }
}

// R9-CASES: kKind0, kKind1, kKind2 (fixture)
__device__ int ok_switch(int kind) {
  switch (kind) {
    case 0:
      return 1;
    case 1:
      return 2;
    default:
      __trap();
  }
}

__device__ void bad_chain(int key) {
  if (key == 0) {  // EXPECT-FINDING
    do_first();
  } else if (key == 1) {
    do_second();
  } else {
    do_first();
  }
}

__device__ void independent_guards(int steps, bool active) {
  if (active) {
    if (steps == 2) prepare_second();
  }
  if (steps == 2) {
    write_pair();
  } else {
    write_one();
  }
}

__device__ void nested_guards(int steps) {
  if (steps == 2) {
    if (steps == 2) {
      write_pair();
    } else {
      write_one();
    }
  }
}

__device__ void ok_chain(int key) {
  // R9-CASES: standard fixture
  if (key == 0) {
    a();
  } else if (key == 1) {
    b();
  } else {
    __trap();
  }
}

__device__ void missing_marker(int key) {
  if (key == 0) a();  // EXPECT-FINDING
  else if (key == 1) b();
  else __trap();
}

__device__ void missing_trap(int key) {
  // R9-CASES: standard fixture
  if (key == 0) {  // EXPECT-FINDING
    a();
  } else if (key == 1) {
    b();
  } else {
    // __trap();
    c();
  }
}

__device__ void missing_default(int kind) {
  // R9-CASES: standard fixture
  switch (kind) {  // EXPECT-FINDING
    case 0:
      a();
      break;
    case 1:
      b();
      break;
  }
}

template <int Width>
__device__ void fixed_width() {
  if constexpr (Width == 1) {
    a();
  } else if constexpr (Width == 2) {
    b();
  } else {
    c();
  }
}
