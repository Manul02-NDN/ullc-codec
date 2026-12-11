// Deblock8x8 luma edge filter (deblock8x8.cpp): returns the correction d, 0 when the edge is kept.
int deblock_d(int p1, int p0, int q0, int q1, int beta, int tc) {
    int hb = beta >> 1;
    if (abs(p0 - q0) < beta && abs(p1 - p0) < hb && abs(q1 - q0) < hb)
        return clamp((9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4, -tc, tc);
    return 0;
}
int db_beta(uint d) { return max(4, int((d * 22u + 128u) >> 8u)); }
int db_tc(uint d)   { return max(1, int((d * 5u + 128u) >> 8u)); }
