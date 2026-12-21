/* Canonical C11 parser for sparknet nodes.json topology maps and version info.
 *
 * Compiled into libsparknet_roce.{so,a} alongside _roce_proxy.c.
 * Zero Python, CUDA, or third-party JSON library dependencies.
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparknet_config.h"
#include "sparknet_version.h"

const char *sparknet_version_string(void) {
    return SPARKNET_VERSION_STRING;
}

int sparknet_version_number(void) {
    return SPARKNET_VERSION_NUMBER;
}

static void cfg_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

int sparknet_parse_cidr_v4(const char *cidr, uint32_t *out_net_host, int *out_prefix) {
    if (!cidr || !out_net_host || !out_prefix) return -1;
    const char *slash = strchr(cidr, '/');
    if (!slash || slash == cidr || slash[1] == '\0') return -1;
    size_t ip_len = (size_t)(slash - cidr);
    if (ip_len >= 64) return -1;
    char ip_buf[64];
    memcpy(ip_buf, cidr, ip_len);
    ip_buf[ip_len] = '\0';

    const char *pfx_str = slash + 1;
    for (const char *q = pfx_str; *q; q++) {
        if (!isdigit((unsigned char)*q)) return -1;
    }
    struct in_addr addr;
    if (inet_pton(AF_INET, ip_buf, &addr) != 1) return -1;
    errno = 0;
    char *end = NULL;
    long pfx = strtol(pfx_str, &end, 10);
    if (errno != 0 || !end || *end != '\0' || pfx < 0 || pfx > 32) return -1;
    *out_net_host = ntohl(addr.s_addr);
    *out_prefix = (int)pfx;
    return 0;
}

int sparknet_parse_topology(const char *name, int *out_topology) {
    if (!name || !out_topology) return -1;
    if (strcmp(name, "auto") == 0 || name[0] == '\0') {
        *out_topology = SPARKNET_TOPOLOGY_AUTO;
        return 0;
    }
    if (strcmp(name, "direct") == 0 || strcmp(name, "switched") == 0) {
        *out_topology = SPARKNET_TOPOLOGY_DIRECT;
        return 0;
    }
    if (strcmp(name, "ring4") == 0) {
        *out_topology = SPARKNET_TOPOLOGY_RING4;
        return 0;
    }
    if (strcmp(name, "mesh4") == 0) {
        *out_topology = SPARKNET_TOPOLOGY_MESH4;
        return 0;
    }
    if (strcmp(name, "chain3") == 0) {
        *out_topology = SPARKNET_TOPOLOGY_CHAIN3;
        return 0;
    }
    return -1;
}

int sparknet_env_traffic_class(void) {
    const char *raw = getenv("SPARKNET_ROCE_TRAFFIC_CLASS");
    if (!raw || raw[0] == '\0') return 0;
    errno = 0;
    char *end = NULL;
    long v = strtol(raw, &end, 0);
    if (errno != 0 || !end || *end != '\0' || v < 0 || v > 255) return -1;
    return (int)v;
}

/* Minimal strict JSON scanner (handles backslash escapes and nested blocks). */
typedef struct {
    const char *s;
    size_t len;
    size_t pos;
} json_cursor_t;

static void j_skip_ws(json_cursor_t *c) {
    while (c->pos < c->len) {
        char ch = c->s[c->pos];
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') c->pos++;
        else break;
    }
}

static int j_parse_string(json_cursor_t *c, char *out, size_t cap) {
    j_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') return -1;
    c->pos++;
    size_t n = 0;
    while (c->pos < c->len) {
        char ch = c->s[c->pos++];
        if (ch == '\\') {
            if (c->pos >= c->len) return -1;
            char esc = c->s[c->pos++];
            switch (esc) {
            case '"':  ch = '"'; break;
            case '\\': ch = '\\'; break;
            case '/':  ch = '/'; break;
            case 'b':  ch = '\b'; break;
            case 'f':  ch = '\f'; break;
            case 'n':  ch = '\n'; break;
            case 'r':  ch = '\r'; break;
            case 't':  ch = '\t'; break;
            default:   ch = esc; break;
            }
        } else if (ch == '"') {
            if (out && cap > 0) out[n < cap ? n : cap - 1] = '\0';
            return (out && n >= cap) ? -1 : 0;
        }
        if (out && cap > 0 && n + 1 < cap) out[n] = ch;
        n++;
    }
    return -1;
}

static int j_skip_balanced(json_cursor_t *c, char open_ch, char close_ch) {
    j_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != open_ch) return -1;
    int depth = 0;
    int in_str = 0;
    int esc = 0;
    while (c->pos < c->len) {
        char ch = c->s[c->pos++];
        if (in_str) {
            if (esc) esc = 0;
            else if (ch == '\\') esc = 1;
            else if (ch == '"') in_str = 0;
            continue;
        }
        if (ch == '"') {
            in_str = 1;
            continue;
        }
        if (ch == open_ch) depth++;
        else if (ch == close_ch) {
            depth--;
            if (depth == 0) return 0;
        }
    }
    return -1;
}

static int j_skip_value(json_cursor_t *c) {
    j_skip_ws(c);
    if (c->pos >= c->len) return -1;
    char ch = c->s[c->pos];
    if (ch == '"') return j_parse_string(c, NULL, 0);
    if (ch == '{') return j_skip_balanced(c, '{', '}');
    if (ch == '[') return j_skip_balanced(c, '[', ']');
    size_t start = c->pos;
    while (c->pos < c->len) {
        char x = c->s[c->pos];
        if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\n' || x == '\r' || x == '\t')
            break;
        c->pos++;
    }
    return (c->pos > start) ? 0 : -1;
}

static int j_parse_int(json_cursor_t *c, int *out) {
    j_skip_ws(c);
    size_t start = c->pos;
    if (c->pos < c->len && (c->s[c->pos] == '-' || c->s[c->pos] == '+')) c->pos++;
    size_t digits = 0;
    while (c->pos < c->len && isdigit((unsigned char)c->s[c->pos])) {
        c->pos++;
        digits++;
    }
    if (digits == 0 || (c->pos - start) >= 32) return -1;
    char buf[32];
    memcpy(buf, c->s + start, c->pos - start);
    buf[c->pos - start] = '\0';
    errno = 0;
    char *end = NULL;
    long v = strtol(buf, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) return -1;
    *out = (int)v;
    return 0;
}

/* Find top-level field in JSON object [obj_start, obj_end).
 * Sets *val_pos to the value start inside s, returns 0 if found, 1 if absent, -1 on syntax error.
 */
static int j_find_field(const char *s, size_t obj_start, size_t obj_end,
                        const char *target_key, size_t *val_pos) {
    json_cursor_t c = {s, obj_end, obj_start};
    j_skip_ws(&c);
    if (c.pos >= c.len || c.s[c.pos] != '{') return -1;
    c.pos++;
    while (c.pos < c.len) {
        j_skip_ws(&c);
        if (c.pos >= c.len) return -1;
        if (c.s[c.pos] == '}') return 1;
        char key[128];
        if (j_parse_string(&c, key, sizeof(key)) != 0) return -1;
        j_skip_ws(&c);
        if (c.pos >= c.len || c.s[c.pos] != ':') return -1;
        c.pos++;
        j_skip_ws(&c);
        if (strcmp(key, target_key) == 0) {
            *val_pos = c.pos;
            return 0;
        }
        if (j_skip_value(&c) != 0) return -1;
        j_skip_ws(&c);
        if (c.pos >= c.len) return -1;
        if (c.s[c.pos] == ',') c.pos++;
        else if (c.s[c.pos] == '}') return 1;
        else return -1;
    }
    return -1;
}

static int j_parse_string_array(const char *s, size_t pos, size_t limit,
                                char out[][SPARKNET_CONFIG_HCA_NAME_MAX], int max_items,
                                int *out_count) {
    json_cursor_t c = {s, limit, pos};
    j_skip_ws(&c);
    if (c.pos >= c.len || c.s[c.pos] != '[') return -1;
    c.pos++;
    int count = 0;
    while (c.pos < c.len) {
        j_skip_ws(&c);
        if (c.pos >= c.len) return -1;
        if (c.s[c.pos] == ']') {
            *out_count = count;
            return 0;
        }
        if (count >= max_items) return -1;
        if (j_parse_string(&c, out[count], SPARKNET_CONFIG_HCA_NAME_MAX) != 0) return -1;
        count++;
        j_skip_ws(&c);
        if (c.pos >= c.len) return -1;
        if (c.s[c.pos] == ',') c.pos++;
        else if (c.s[c.pos] == ']') {
            *out_count = count;
            return 0;
        } else return -1;
    }
    return -1;
}

static int add_or_find_hca(sparknet_rank_config_t *cfg, const char *name) {
    for (int i = 0; i < cfg->n_hca; i++) {
        if (strcmp(cfg->hca_names[i], name) == 0) return i;
    }
    if (cfg->n_hca >= SPARKNET_CONFIG_MAX_LOCAL_HCAS) return -1;
    size_t len = strlen(name);
    if (len == 0 || len >= SPARKNET_CONFIG_HCA_NAME_MAX) return -1;
    int idx = cfg->n_hca++;
    memcpy(cfg->hca_names[idx], name, len + 1);
    return idx;
}

int sparknet_parse_rank_config(
    const char *json_text,
    int rank,
    int topology_override,
    sparknet_rank_config_t *out,
    char *err,
    size_t err_cap
) {
    if (!json_text || !out) {
        cfg_set_err(err, err_cap, "sparknet_parse_rank_config: NULL argument");
        return -1;
    }
    if (topology_override < SPARKNET_TOPOLOGY_AUTO || topology_override > SPARKNET_TOPOLOGY_CHAIN3) {
        cfg_set_err(err, err_cap, "invalid topology_override: %d", topology_override);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    for (int i = 0; i < SPARKNET_CONFIG_MAX_PEERS * SPARKNET_CONFIG_MAX_STRIPES; i++) {
        out->route_hca[i] = -1;
    }
    out->rank = rank;

    int tc = sparknet_env_traffic_class();
    if (tc < 0) {
        cfg_set_err(err, err_cap, "invalid SPARKNET_ROCE_TRAFFIC_CLASS environment value");
        return -1;
    }
    out->traffic_class = tc;

    size_t total_len = strlen(json_text);
    size_t nodes_pos = 0;
    if (j_find_field(json_text, 0, total_len, "nodes", &nodes_pos) != 0) {
        cfg_set_err(err, err_cap, "nodes.json missing top-level \"nodes\" array");
        return -1;
    }

    json_cursor_t arr = {json_text, total_len, nodes_pos};
    j_skip_ws(&arr);
    if (arr.pos >= arr.len || arr.s[arr.pos] != '[') {
        cfg_set_err(err, err_cap, "\"nodes\" field is not a JSON array");
        return -1;
    }
    arr.pos++;

    int world = 0;
    int found = 0;
    int found_rank0 = 0;
    size_t rank_obj_start = 0, rank_obj_end = 0;
    size_t rank0_obj_start = 0, rank0_obj_end = 0;
    while (arr.pos < arr.len) {
        j_skip_ws(&arr);
        if (arr.pos >= arr.len) {
            cfg_set_err(err, err_cap, "unterminated \"nodes\" array");
            return -1;
        }
        if (arr.s[arr.pos] == ']') break;
        size_t obj_start = arr.pos;
        if (j_skip_balanced(&arr, '{', '}') != 0) {
            cfg_set_err(err, err_cap, "malformed node object in \"nodes\" array");
            return -1;
        }
        size_t obj_end = arr.pos;
        size_t rank_val_pos = 0;
        int node_rank = world;
        int rf = j_find_field(json_text, obj_start, obj_end, "rank", &rank_val_pos);
        if (rf < 0) {
            cfg_set_err(err, err_cap, "malformed node object while looking up \"rank\"");
            return -1;
        }
        if (rf == 0) {
            json_cursor_t rc = {json_text, obj_end, rank_val_pos};
            if (j_parse_int(&rc, &node_rank) != 0) {
                cfg_set_err(err, err_cap, "invalid integer \"rank\" in nodes.json");
                return -1;
            }
        }
        if (node_rank == 0) {
            found_rank0 = 1;
            rank0_obj_start = obj_start;
            rank0_obj_end = obj_end;
        }
        if (node_rank == rank) {
            if (found) {
                cfg_set_err(err, err_cap, "duplicate rank %d in nodes.json", rank);
                return -1;
            }
            found = 1;
            rank_obj_start = obj_start;
            rank_obj_end = obj_end;
        }
        world++;
        j_skip_ws(&arr);
        if (arr.pos < arr.len && arr.s[arr.pos] == ',') arr.pos++;
        else if (arr.pos < arr.len && arr.s[arr.pos] == ']') break;
        else {
            cfg_set_err(err, err_cap, "expected ',' or ']' in \"nodes\" array");
            return -1;
        }
    }

    if (world < 2 || world > SPARKNET_CONFIG_MAX_PEERS) {
        cfg_set_err(err, err_cap, "unsupported world size %d (expected 2..%d)",
                    world, SPARKNET_CONFIG_MAX_PEERS);
        return -1;
    }
    if (!found || rank < 0 || rank >= world) {
        cfg_set_err(err, err_cap, "rank %d not found in nodes.json (world=%d)", rank, world);
        return -1;
    }
    out->world = world;

    /* Parse peer HCA routes from either roce_peer_hcas (switchless) or roce_hcas (switched). */
    int peer_counts[SPARKNET_CONFIG_MAX_PEERS];
    char peer_names[SPARKNET_CONFIG_MAX_PEERS][SPARKNET_CONFIG_MAX_STRIPES][SPARKNET_CONFIG_HCA_NAME_MAX];
    memset(peer_counts, 0, sizeof(peer_counts));
    memset(peer_names, 0, sizeof(peer_names));

    size_t ph_pos = 0, rh_pos = 0;
    int has_peer_hcas = (j_find_field(json_text, rank_obj_start, rank_obj_end, "roce_peer_hcas", &ph_pos) == 0);
    int has_roce_hcas = (j_find_field(json_text, rank_obj_start, rank_obj_end, "roce_hcas", &rh_pos) == 0);

    int n_stripes = 0;
    if (has_peer_hcas) {
        json_cursor_t obj = {json_text, rank_obj_end, ph_pos};
        j_skip_ws(&obj);
        if (obj.pos >= obj.len || obj.s[obj.pos] != '{') {
            cfg_set_err(err, err_cap, "roce_peer_hcas is not a JSON object");
            return -1;
        }
        obj.pos++;
        while (obj.pos < obj.len) {
            j_skip_ws(&obj);
            if (obj.pos >= obj.len) {
                cfg_set_err(err, err_cap, "unterminated roce_peer_hcas");
                return -1;
            }
            if (obj.s[obj.pos] == '}') break;
            char pkey[32];
            if (j_parse_string(&obj, pkey, sizeof(pkey)) != 0) {
                cfg_set_err(err, err_cap, "invalid peer key in roce_peer_hcas");
                return -1;
            }
            errno = 0;
            char *pend = NULL;
            long peer = strtol(pkey, &pend, 10);
            if (errno != 0 || !pend || *pend != '\0' || peer < 0 || peer >= world || peer == rank) {
                cfg_set_err(err, err_cap, "invalid peer rank %s in roce_peer_hcas", pkey);
                return -1;
            }
            j_skip_ws(&obj);
            if (obj.pos >= obj.len || obj.s[obj.pos] != ':') {
                cfg_set_err(err, err_cap, "expected ':' after peer key in roce_peer_hcas");
                return -1;
            }
            obj.pos++;
            int cnt = 0;
            size_t arr_start = obj.pos;
            if (j_skip_balanced(&obj, '[', ']') != 0) {
                cfg_set_err(err, err_cap, "peer %ld entry in roce_peer_hcas is not an array", peer);
                return -1;
            }
            if (j_parse_string_array(json_text, arr_start, obj.pos,
                                     peer_names[peer], SPARKNET_CONFIG_MAX_STRIPES, &cnt) != 0 || cnt < 1) {
                cfg_set_err(err, err_cap, "invalid HCA list for peer %ld in roce_peer_hcas", peer);
                return -1;
            }
            peer_counts[peer] = cnt;
            if (cnt > n_stripes) n_stripes = cnt;
            j_skip_ws(&obj);
            if (obj.pos < obj.len && obj.s[obj.pos] == ',') obj.pos++;
            else if (obj.pos < obj.len && obj.s[obj.pos] == '}') break;
            else {
                cfg_set_err(err, err_cap, "malformed roce_peer_hcas object");
                return -1;
            }
        }
    } else if (has_roce_hcas) {
        char shared[SPARKNET_CONFIG_MAX_STRIPES][SPARKNET_CONFIG_HCA_NAME_MAX];
        int cnt = 0;
        if (j_parse_string_array(json_text, rh_pos, rank_obj_end,
                                 shared, SPARKNET_CONFIG_MAX_STRIPES, &cnt) != 0 || cnt < 1) {
            cfg_set_err(err, err_cap, "invalid roce_hcas array for rank %d", rank);
            return -1;
        }
        n_stripes = cnt;
        for (int p = 0; p < world; p++) {
            if (p == rank) continue;
            peer_counts[p] = cnt;
            for (int l = 0; l < cnt; l++) {
                memcpy(peer_names[p][l], shared[l], SPARKNET_CONFIG_HCA_NAME_MAX);
            }
        }
    } else {
        cfg_set_err(err, err_cap, "rank %d missing both roce_peer_hcas and roce_hcas", rank);
        return -1;
    }

    if (n_stripes < 1 || n_stripes > SPARKNET_CONFIG_MAX_STRIPES) {
        cfg_set_err(err, err_cap, "invalid stripe count %d for rank %d", n_stripes, rank);
        return -1;
    }
    out->n_stripes = n_stripes;

    /* Determine topology (auto-infer or apply explicit override). */
    int ring4 = topology_override;
    if (ring4 == SPARKNET_TOPOLOGY_AUTO) {
        if (world == 4) {
            int opp = (rank + 2) % 4;
            int next = (rank + 1) % 4;
            int prev = (rank + 3) % 4;
            if (peer_counts[opp] == 0 && peer_counts[next] > 0 && peer_counts[prev] > 0) {
                ring4 = SPARKNET_TOPOLOGY_RING4;
            } else if (n_stripes == 4 && peer_counts[opp] == 4) {
                ring4 = SPARKNET_TOPOLOGY_MESH4;
            } else {
                ring4 = SPARKNET_TOPOLOGY_DIRECT;
            }
        } else if (world == 3 && has_peer_hcas) {
            if ((rank == 0 && peer_counts[1] > 0 && peer_counts[2] == 0) ||
                (rank == 2 && peer_counts[1] > 0 && peer_counts[0] == 0)) {
                ring4 = SPARKNET_TOPOLOGY_CHAIN3;
            } else if (rank == 1 && found_rank0) {
                /* Rank 1 has cables to both 0 and 2 in both a triangle and a
                 * chain; check whether rank 0 reaches rank 2 directly. */
                size_t r0_ph = 0;
                if (j_find_field(json_text, rank0_obj_start, rank0_obj_end, "roce_peer_hcas", &r0_ph) == 0) {
                    size_t r0_p2 = 0;
                    int has_p2 = j_find_field(json_text, r0_ph, rank0_obj_end, "2", &r0_p2);
                    ring4 = (has_p2 == 1) ? SPARKNET_TOPOLOGY_CHAIN3 : SPARKNET_TOPOLOGY_DIRECT;
                } else {
                    ring4 = SPARKNET_TOPOLOGY_DIRECT;
                }
            } else {
                ring4 = SPARKNET_TOPOLOGY_DIRECT;
            }
        } else {
            ring4 = SPARKNET_TOPOLOGY_DIRECT;
        }
    }
    out->ring4 = ring4;

    /* Populate local HCA table and flat route_hca[peer * n_stripes + lane]. */
    for (int p = 0; p < world; p++) {
        if (p == rank) continue;
        if (ring4 == SPARKNET_TOPOLOGY_RING4 && p == (rank + 2) % world) continue;
        if (ring4 == SPARKNET_TOPOLOGY_CHAIN3 && ((rank == 0 && p == 2) || (rank == 2 && p == 0))) continue;
        if (peer_counts[p] <= 0) {
            cfg_set_err(err, err_cap, "rank %d missing HCA route for adjacent peer %d", rank, p);
            return -1;
        }
        for (int l = 0; l < peer_counts[p]; l++) {
            int h = add_or_find_hca(out, peer_names[p][l]);
            if (h < 0) {
                cfg_set_err(err, err_cap, "rank %d exceeds max local HCAs (%d)",
                            rank, SPARKNET_CONFIG_MAX_LOCAL_HCAS);
                return -1;
            }
            out->route_hca[p * n_stripes + l] = h;
        }
    }
    if (out->n_hca < 1) {
        cfg_set_err(err, err_cap, "rank %d has no configured HCAs", rank);
        return -1;
    }

    /* Parse optional roce_subnets map (defaults to 0.0.0.0/0 if absent). */
    size_t sub_pos = 0;
    int sf = j_find_field(json_text, rank_obj_start, rank_obj_end, "roce_subnets", &sub_pos);
    if (sf < 0) {
        cfg_set_err(err, err_cap, "malformed node object while looking up roce_subnets");
        return -1;
    }
    if (sf == 0) {
        json_cursor_t sub = {json_text, rank_obj_end, sub_pos};
        j_skip_ws(&sub);
        if (sub.pos >= sub.len || sub.s[sub.pos] != '{') {
            cfg_set_err(err, err_cap, "roce_subnets is not a JSON object");
            return -1;
        }
        sub.pos++;
        while (sub.pos < sub.len) {
            j_skip_ws(&sub);
            if (sub.pos >= sub.len) {
                cfg_set_err(err, err_cap, "unterminated roce_subnets");
                return -1;
            }
            if (sub.s[sub.pos] == '}') break;
            char hname[SPARKNET_CONFIG_HCA_NAME_MAX];
            char cidr[64];
            if (j_parse_string(&sub, hname, sizeof(hname)) != 0) {
                cfg_set_err(err, err_cap, "invalid HCA key in roce_subnets");
                return -1;
            }
            j_skip_ws(&sub);
            if (sub.pos >= sub.len || sub.s[sub.pos] != ':') {
                cfg_set_err(err, err_cap, "expected ':' in roce_subnets");
                return -1;
            }
            sub.pos++;
            if (j_parse_string(&sub, cidr, sizeof(cidr)) != 0) {
                cfg_set_err(err, err_cap, "invalid CIDR string for %s in roce_subnets", hname);
                return -1;
            }
            uint32_t net = 0;
            int pfx = 0;
            if (sparknet_parse_cidr_v4(cidr, &net, &pfx) != 0) {
                cfg_set_err(err, err_cap, "invalid IPv4 CIDR \"%s\" for %s", cidr, hname);
                return -1;
            }
            for (int h = 0; h < out->n_hca; h++) {
                if (strcmp(out->hca_names[h], hname) == 0) {
                    out->gid_network[h] = net;
                    out->gid_prefix[h] = pfx;
                }
            }
            j_skip_ws(&sub);
            if (sub.pos < sub.len && sub.s[sub.pos] == ',') sub.pos++;
            else if (sub.pos < sub.len && sub.s[sub.pos] == '}') break;
            else {
                cfg_set_err(err, err_cap, "malformed roce_subnets object");
                return -1;
            }
        }
    }
    return 0;
}

int sparknet_load_rank_config(
    const char *json_path,
    int rank,
    int topology_override,
    sparknet_rank_config_t *out,
    char *err,
    size_t err_cap
) {
    if (!json_path || json_path[0] == '\0') {
        cfg_set_err(err, err_cap, "sparknet_load_rank_config: empty path");
        return -1;
    }
    FILE *fp = fopen(json_path, "rb");
    if (!fp) {
        cfg_set_err(err, err_cap, "cannot open %s: %s", json_path, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        cfg_set_err(err, err_cap, "cannot seek %s", json_path);
        return -1;
    }
    long sz = ftell(fp);
    if (sz < 0 || sz > (16L * 1024L * 1024L)) {
        fclose(fp);
        cfg_set_err(err, err_cap, "invalid file size for %s", json_path);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        cfg_set_err(err, err_cap, "cannot rewind %s", json_path);
        return -1;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        cfg_set_err(err, err_cap, "out of memory reading %s", json_path);
        return -1;
    }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) {
        free(buf);
        cfg_set_err(err, err_cap, "short read on %s", json_path);
        return -1;
    }
    buf[sz] = '\0';
    int rc = sparknet_parse_rank_config(buf, rank, topology_override, out, err, err_cap);
    free(buf);
    return rc;
}
