/* Version and ABI macros for dgx-spark-networking (sparknet). */
#ifndef SPARKNET_VERSION_H
#define SPARKNET_VERSION_H

#ifdef __cplusplus
extern "C" {
#endif

#define SPARKNET_VERSION_MAJOR 0
#define SPARKNET_VERSION_MINOR 9
#define SPARKNET_VERSION_PATCH 4

#define SPARKNET_VERSION_NUMBER \
    ((SPARKNET_VERSION_MAJOR * 10000) + (SPARKNET_VERSION_MINOR * 100) + SPARKNET_VERSION_PATCH)

#define SPARKNET_VERSION_STRING "0.9.4"

#define SPARKNET_VERSION_AT_LEAST(maj, min, pat) \
    (SPARKNET_VERSION_NUMBER >= (((maj) * 10000) + ((min) * 100) + (pat)))

/* Runtime library version reported by libsparknet_roce.{so,a}. */
const char *sparknet_version_string(void);
int sparknet_version_number(void);

#ifdef __cplusplus
}
#endif

#endif /* SPARKNET_VERSION_H */
