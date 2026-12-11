kernel void k(global int* out, int base) {
    out[get_local_id(0)] = get_local_id(0) * 3 + base;
}
