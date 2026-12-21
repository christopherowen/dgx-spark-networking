/* Canonical C topology and rank-configuration parser for sparknet node maps.
 *
 * Parses sparknet's nodes.json format (roce_peer_hcas, roce_subnets, rank,
 * topology auto-detection) into a flat sparknet_rank_config_t ready for
 * roce_create_from_config(), roce_p2p_create_from_config(), and
 * roce_mesh_create_from_config().
 *
 * Plain C11 with no Python, CUDA, or external JSON library dependencies.
 */
#ifndef SPARKNET_CONFIG_H
#define SPARKNET_CONFIG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPARKNET_CONFIG_MAX_PEERS 16
#define SPARKNET_CONFIG_MAX_LOCAL_HCAS 4
#define SPARKNET_CONFIG_MAX_STRIPES 4
#define SPARKNET_CONFIG_HCA_NAME_MAX 64

typedef enum sparknet_topology_e {
    SPARKNET_TOPOLOGY_AUTO   = -1,
    SPARKNET_TOPOLOGY_DIRECT = 0,  /* direct / switched K_N */
    SPARKNET_TOPOLOGY_RING4  = 1,  /* 4-node switchless ring with host relay */
    SPARKNET_TOPOLOGY_MESH4  = 2,  /* 4-node full-mesh */
    SPARKNET_TOPOLOGY_CHAIN3 = 3,  /* 3-node switchless open chain 0-1-2 with rank-1 host relay */
} sparknet_topology_t;

typedef struct sparknet_rank_config_s {
    int      world;
    int      rank;
    int      ring4;          /* sparknet_topology_t: 0=direct, 1=ring4, 2=mesh4, 3=chain3 */
    int      n_hca;
    int      n_stripes;
    int      traffic_class;
    char     hca_names[SPARKNET_CONFIG_MAX_LOCAL_HCAS][SPARKNET_CONFIG_HCA_NAME_MAX];
    uint32_t gid_network[SPARKNET_CONFIG_MAX_LOCAL_HCAS];
    int      gid_prefix[SPARKNET_CONFIG_MAX_LOCAL_HCAS];
    int      route_hca[SPARKNET_CONFIG_MAX_PEERS * SPARKNET_CONFIG_MAX_STRIPES];
} sparknet_rank_config_t;

/* Parse an IPv4 CIDR string ("10.12.1.0/24") into host-order network + prefix.
 * Returns 0 on success, -1 on invalid input.
 */
int sparknet_parse_cidr_v4(const char *cidr, uint32_t *out_net_host, int *out_prefix);

/* Parse a topology name ("auto", "direct", "switched", "ring4", "mesh4", "chain3").
 * Returns 0 on success, -1 on unknown name.
 */
int sparknet_parse_topology(const char *name, int *out_topology);

/* Read SPARKNET_ROCE_TRAFFIC_CLASS from environment (0..255, default 0).
 * Returns -1 if set to an invalid value.
 */
int sparknet_env_traffic_class(void);

/* Parse a sparknet nodes.json document from a NUL-terminated JSON string.
 * topology_override: SPARKNET_TOPOLOGY_AUTO (-1) to infer from peer routes,
 * or an explicit SPARKNET_TOPOLOGY_DIRECT / RING4 / MESH4 value.
 * Returns 0 on success, -1 on error (writing a message to err if non-NULL).
 */
int sparknet_parse_rank_config(
    const char *json_text,
    int rank,
    int topology_override,
    sparknet_rank_config_t *out,
    char *err,
    size_t err_cap
);

/* Load and parse a sparknet nodes.json file from disk.
 * Returns 0 on success, -1 on error (writing a message to err if non-NULL).
 */
int sparknet_load_rank_config(
    const char *json_path,
    int rank,
    int topology_override,
    sparknet_rank_config_t *out,
    char *err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* SPARKNET_CONFIG_H */
