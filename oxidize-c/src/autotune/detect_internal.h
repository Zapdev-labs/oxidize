#pragma once

#include <stdio.h>

#include "oxidize/detect.h"

/* Fill n_logical, n_cores and n_sockets from text in /proc/cpuinfo format. */
void oc_detect_parse_cpuinfo(FILE *f, OcDetectInfo *info);
