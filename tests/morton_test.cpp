// Morton keys against a plain bit loop, over the whole coordinate range.
#include "Morton.h"
#include <iostream>

static t_octree_key reference(t_coord x, t_coord y, t_coord z) {
  t_octree_key key = 0;
  for (int i = 0; i < 16; ++i)
    key |= t_octree_key(x >> i & 1) << 3 * i | t_octree_key(y >> i & 1) << (3 * i + 1) |
           t_octree_key(z >> i & 1) << (3 * i + 2);
  return key;
}

int main() {
  // A fixed linear congruential sequence covers all bit positions.
  unsigned state = 1;
  auto next = [&] { return (state = state * 1664525u + 1013904223u) >> 16; };
  for (int i = 0; i < 1000000; ++i) {
    const unsigned mask = i % 2 ? 0xffff : 0xff;
    const t_coord x = next() & mask, y = next() & mask, z = next() & mask;
    const t_octree_key key = Morton::encode(x, y, z);
    const bool ok = key == reference(x, y, z) &&
        Morton::decode(key) == std::array<t_coord, 3>{x, y, z} &&
        Morton::parent(key) == Morton::encode(x / 2, y / 2, z / 2) &&
        Morton::childPosition(key) == (x & 1) + 2 * (y & 1) + 4 * (z & 1) &&
        (x == 65535 || Morton::incX(key) == Morton::encode(x + 1, y, z)) &&
        (y == 65535 || Morton::incY(key) == Morton::encode(x, y + 1, z)) &&
        (z == 65535 || Morton::incZ(key) == Morton::encode(x, y, z + 1));
    if (!ok) {
      std::cerr << "wrong Morton key for " << x << ' ' << y << ' ' << z << '\n';
      return 1;
    }
  }
}
