// Standalone C11 + C++17 unit tests for sparknet.h / sparknet.hpp / _roce_config.c.
// Compiled under -Wall -Wextra -Werror -fsanitize=address,undefined without libibverbs.

#include "sparknet.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef SPARKNET_TEST_STUBS
extern "C" {
void roce_stop(roce_ctx_t *) {}
void roce_destroy(roce_ctx_t *) {}
int roce_failed(roce_ctx_t *) { return 0; }
void roce_p2p_stop(roce_p2p_ctx_t *) {}
void roce_p2p_destroy(roce_p2p_ctx_t *) {}
int roce_p2p_failed(roce_p2p_ctx_t *) { return 0; }
void roce_mesh_stop(roce_mesh_t *) {}
void roce_mesh_destroy(roce_mesh_t *) {}
int roce_mesh_is_ring4(const roce_mesh_t *) { return 0; }
int roce_mesh_failed(const roce_mesh_t *) { return 0; }
}
#endif

static void test_version_macros() {
    static_assert(SPARKNET_VERSION_MAJOR == 0, "major version");
    static_assert(SPARKNET_VERSION_MINOR == 9, "minor version");
    static_assert(SPARKNET_VERSION_PATCH == 4, "patch version");
    static_assert(SPARKNET_VERSION_AT_LEAST(0, 8, 0), "version at least 0.8.0");
    static_assert(SPARKNET_VERSION_AT_LEAST(0, 9, 4), "version at least 0.9.4");
    static_assert(!SPARKNET_VERSION_AT_LEAST(0, 10, 0), "not yet 0.10.0");
    static_assert(SPARKNET_ROCE_MESH_ABI_VERSION == 2, "roce mesh abi v2");
    static_assert(SPARKNET_ROCE_MESH_MAX_WORLD == 8, "roce mesh max world 8");
    assert(std::strcmp(sparknet::version_string(), "0.9.4") == 0);
    assert(sparknet::version_number() == 904);
}

static void test_cidr_and_topology() {
    uint32_t net = 0;
    int pfx = -1;
    assert(sparknet_parse_cidr_v4("10.12.1.0/24", &net, &pfx) == 0);
    assert(net == 0x0A0C0100u && pfx == 24);
    assert(sparknet_parse_cidr_v4("0.0.0.0/0", &net, &pfx) == 0);
    assert(net == 0u && pfx == 0);
    assert(sparknet_parse_cidr_v4("10.12.1.0", &net, &pfx) == -1);
    assert(sparknet_parse_cidr_v4("10.12.1.0/33", &net, &pfx) == -1);
    assert(sparknet_parse_cidr_v4("999.0.0.1/24", &net, &pfx) == -1);
    assert(sparknet_parse_cidr_v4("10.12.1.0/24x", &net, &pfx) == -1);

    int topo = -99;
    assert(sparknet_parse_topology("auto", &topo) == 0 && topo == SPARKNET_TOPOLOGY_AUTO);
    assert(sparknet_parse_topology("direct", &topo) == 0 && topo == SPARKNET_TOPOLOGY_DIRECT);
    assert(sparknet_parse_topology("switched", &topo) == 0 && topo == SPARKNET_TOPOLOGY_DIRECT);
    assert(sparknet_parse_topology("ring4", &topo) == 0 && topo == SPARKNET_TOPOLOGY_RING4);
    assert(sparknet_parse_topology("mesh4", &topo) == 0 && topo == SPARKNET_TOPOLOGY_MESH4);
    assert(sparknet_parse_topology("chain3", &topo) == 0 && topo == SPARKNET_TOPOLOGY_CHAIN3);
    assert(sparknet_parse_topology("bogus", &topo) == -1);
}

static void test_example_maps() {
    // 1. tp4-ring (switchless 4-node ring, auto-detected ring4=1, 4 HCAs, 2 stripes)
    for (int r = 0; r < 4; ++r) {
        sparknet::RankConfig cfg;
        std::string err;
        bool ok = sparknet::RankConfig::from_file(
            "sparknet/topology/examples/tp4-ring.json", r, cfg, err);
        assert(ok && err.empty());
        assert(cfg.world() == 4);
        assert(cfg.rank() == r);
        assert(cfg.ring4() == SPARKNET_TOPOLOGY_RING4);
        assert(cfg.n_hca() == 4);
        assert(cfg.n_stripes() == 2);
        int opp = (r + 2) % 4;
        assert(cfg.route_hca(r, 0) == -1);
        assert(cfg.route_hca(opp, 0) == -1);
        assert(cfg.route_hca((r + 1) % 4, 0) >= 0);
        assert(cfg.route_hca((r + 1) % 4, 1) >= 0);
        assert(cfg.route_hca((r + 3) % 4, 0) >= 0);
        assert(cfg.route_hca((r + 3) % 4, 1) >= 0);
        for (int h = 0; h < cfg.n_hca(); ++h) {
            assert(cfg.gid_prefix(h) == 24);
            assert((cfg.gid_network(h) >> 24) == 10u);
        }
    }

    // 2. switched (4-node switched fabric via roce_hcas, auto-detected ring4=0)
    for (int r = 0; r < 4; ++r) {
        sparknet::RankConfig cfg;
        std::string err;
        bool ok = sparknet::RankConfig::from_file(
            "sparknet/topology/examples/switched.json", r, cfg, err);
        assert(ok && err.empty());
        assert(cfg.world() == 4);
        assert(cfg.rank() == r);
        assert(cfg.ring4() == SPARKNET_TOPOLOGY_DIRECT);
        assert(cfg.n_hca() == 2);
        assert(cfg.n_stripes() == 2);
        assert(cfg.hca_name(0) == "rocep1s0f0");
        assert(cfg.hca_name(1) == "roceP2p1s0f0");
        for (int p = 0; p < 4; ++p) {
            if (p == r) {
                assert(cfg.route_hca(p, 0) == -1);
            } else {
                assert(cfg.route_hca(p, 0) == 0);
                assert(cfg.route_hca(p, 1) == 1);
            }
        }
    }

    // 3. tp3-triangle (3-node direct)
    for (int r = 0; r < 3; ++r) {
        sparknet::RankConfig cfg;
        std::string err;
        bool ok = sparknet::RankConfig::from_file(
            "sparknet/topology/examples/tp3-triangle.json", r, cfg, err);
        assert(ok && err.empty());
        assert(cfg.world() == 3);
        assert(cfg.ring4() == SPARKNET_TOPOLOGY_DIRECT);
        assert(cfg.n_stripes() == 2);
    }

    // 4. tp3-chain (3-node open chain, auto-detected chain3=3 on all ranks including rank 1)
    for (int r = 0; r < 3; ++r) {
        sparknet::RankConfig cfg;
        std::string err;
        bool ok = sparknet::RankConfig::from_file(
            "sparknet/topology/examples/tp3-chain.json", r, cfg, err);
        assert(ok && err.empty());
        assert(cfg.world() == 3);
        assert(cfg.rank() == r);
        assert(cfg.ring4() == SPARKNET_TOPOLOGY_CHAIN3);
        assert(cfg.n_stripes() == 2);
        assert(cfg.n_hca() == (r == 1 ? 4 : 2));
        if (r == 0) {
            assert(cfg.route_hca(1, 0) >= 0 && cfg.route_hca(1, 1) >= 0);
            assert(cfg.route_hca(2, 0) == -1);
        } else if (r == 1) {
            assert(cfg.route_hca(0, 0) >= 0 && cfg.route_hca(2, 0) >= 0);
        } else {
            assert(cfg.route_hca(1, 0) >= 0 && cfg.route_hca(1, 1) >= 0);
            assert(cfg.route_hca(0, 0) == -1);
        }
    }

    // 5. tp2-direct (2-node direct)
    for (int r = 0; r < 2; ++r) {
        sparknet::RankConfig cfg;
        std::string err;
        bool ok = sparknet::RankConfig::from_file(
            "sparknet/topology/examples/tp2-direct.json", r, cfg, err);
        assert(ok && err.empty());
        assert(cfg.world() == 2);
        assert(cfg.ring4() == SPARKNET_TOPOLOGY_DIRECT);
    }
}

static void test_error_handling_and_escaped_json() {
    sparknet::RankConfig cfg;
    std::string err;
    assert(!sparknet::RankConfig::from_file("does-not-exist.json", 0, cfg, err));
    assert(!err.empty());

    assert(!sparknet::RankConfig::from_json("{\"nodes\": []}", 0, cfg, err));
    assert(!err.empty());

    // Escaped quotes inside unrelated fields must not confuse the scanner.
    const std::string json =
        "{"
        "  \"note\": \"escaped \\\"quote\\\" and {braces}\","
        "  \"nodes\": ["
        "    {\"name\": \"a\", \"rank\": 0, \"roce_hcas\": [\"mlx5_0\"], \"roce_subnets\": {\"mlx5_0\": \"10.1.0.0/16\"}},"
        "    {\"name\": \"b\", \"rank\": 1, \"roce_hcas\": [\"mlx5_0\"], \"roce_subnets\": {\"mlx5_0\": \"10.1.0.0/16\"}}"
        "  ]"
        "}";
    err.clear();
    assert(sparknet::RankConfig::from_json(json, 1, cfg, err));
    assert(cfg.world() == 2 && cfg.rank() == 1 && cfg.n_hca() == 1 && cfg.n_stripes() == 1);
    assert(cfg.hca_name(0) == "mlx5_0");
    assert(cfg.gid_network(0) == 0x0A010000u && cfg.gid_prefix(0) == 16);
}

static void test_raii_default_state() {
    // Move-only empty handles must be safe to move, query, and destroy without libibverbs.
    sparknet::RoceProxy p1;
    assert(!p1);
    assert(!p1.failed());
    sparknet::RoceProxy p2 = std::move(p1);
    assert(!p2);

    sparknet::RoceMesh m1;
    assert(!m1);
    assert(!m1.is_ring4());
    assert(!m1.failed());
    sparknet::RoceMesh m2 = std::move(m1);
    assert(!m2);

    sparknet::RoceP2P pp1;
    assert(!pp1);
    sparknet::RoceP2P pp2 = std::move(pp1);
    assert(!pp2);
}

int main() {
    test_version_macros();
    test_cidr_and_topology();
    test_example_maps();
    test_error_handling_and_escaped_json();
    test_raii_default_state();
    std::printf("PASS: test_c_api (version, cidr, topology, 4 example maps, escaped JSON, C++17 RAII)\n");
    return 0;
}
