/*
 * vnpu: generic VIPLite runtime kernel for Allwinner A733 / Vivante VIP9000 NPU.
 * Loads any .nb (NBG) network with 1..16 inputs and 1..16 outputs, queries all
 * buffer formats / quantization params, and executes networks via C calls.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vip_lite.h"

#define MAX_IO 16

typedef struct {
    vip_buffer buf;
    void *ptr;
    uint32_t bytes, count;
    vip_enum fmt, qf;
    int32_t fp;
    float scale;
    int32_t zp;
    uint32_t dims;
    uint32_t sizes[6];
} Tensor;

typedef struct {
    vip_network net;
    uint32_t nin, nout;
    Tensor in[MAX_IO];
    Tensor out[MAX_IO];
    char info_json[65536];
} Net;

static int g_init = 0;

static int make_tensor(vip_network net, int is_out, uint32_t idx, Tensor *t) {
    vip_buffer_create_params_t p;
    uint32_t sizes[6] = {0};
    memset(&p, 0, sizeof(p));
    vip_status_e (*q)(vip_network, vip_uint32_t, vip_enum, void *) =
        is_out ? vip_query_output : vip_query_input;

    if (q(net, idx, VIP_BUFFER_PROP_NUM_OF_DIMENSION, &t->dims) != VIP_SUCCESS) return -1;
    if (q(net, idx, VIP_BUFFER_PROP_SIZES_OF_DIMENSION, sizes) != VIP_SUCCESS) return -1;
    if (q(net, idx, VIP_BUFFER_PROP_DATA_FORMAT, &t->fmt) != VIP_SUCCESS) return -1;
    if (q(net, idx, VIP_BUFFER_PROP_QUANT_FORMAT, &t->qf) != VIP_SUCCESS) return -1;
    t->fp = 0;
    t->scale = 1.0f;
    t->zp = 0;
    if (t->qf == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT)
        q(net, idx, VIP_BUFFER_PROP_FIXED_POINT_POS, &t->fp);
    else if (t->qf == VIP_BUFFER_QUANTIZE_TF_ASYMM) {
        q(net, idx, VIP_BUFFER_PROP_TF_SCALE, &t->scale);
        q(net, idx, VIP_BUFFER_PROP_TF_ZERO_POINT, &t->zp);
    }

    p.num_of_dims = t->dims;
    uint32_t cnt = 1, esz = 2;
    for (uint32_t i = 0; i < t->dims && i < 6; i++) {
        t->sizes[i] = sizes[i];
        p.sizes[i] = sizes[i];
        cnt *= sizes[i];
    }
    switch (t->fmt) {
        case VIP_BUFFER_FORMAT_FP32: esz = 4; break;
        case VIP_BUFFER_FORMAT_FP16:
        case VIP_BUFFER_FORMAT_INT16:
        case VIP_BUFFER_FORMAT_UINT16: esz = 2; break;
        case VIP_BUFFER_FORMAT_INT8:
        case VIP_BUFFER_FORMAT_UINT8: esz = 1; break;
        case VIP_BUFFER_FORMAT_INT32:
        case VIP_BUFFER_FORMAT_UINT32: esz = 4; break;
        default: esz = 1; break;
    }
    p.data_format = t->fmt;
    p.quant_format = t->qf;
    if (t->qf == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT)
        p.quant_data.dfp.fixed_point_pos = t->fp;
    else if (t->qf == VIP_BUFFER_QUANTIZE_TF_ASYMM) {
        p.quant_data.affine.scale = t->scale;
        p.quant_data.affine.zeroPoint = t->zp;
    }
    p.memory_type = VIP_BUFFER_MEMORY_TYPE_DEFAULT;

    if (vip_create_buffer(&p, sizeof(p), &t->buf) != VIP_SUCCESS) {
        fprintf(stderr, "vnpu: create buffer failed\n");
        return -1;
    }
    t->count = cnt;
    t->bytes = cnt * esz;
    t->ptr = vip_map_buffer(t->buf);
    return t->ptr ? 0 : -1;
}

static void append_tensor_json(char *dst, size_t cap, size_t *pos, const Tensor *t) {
    int n = snprintf(dst + *pos, cap - *pos,
        "{\"bytes\":%u,\"count\":%u,\"fmt\":%d,\"qf\":%d,\"fp\":%d,\"scale\":%.9g,\"zp\":%d,\"dims\":%u,\"sizes\":[",
        t->bytes, t->count, (int)t->fmt, (int)t->qf, (int)t->fp, t->scale, (int)t->zp, t->dims);
    if (n > 0) *pos += (size_t)n;
    for (uint32_t i = 0; i < t->dims && i < 6; i++) {
        int m = snprintf(dst + *pos, cap - *pos, i ? ",%u" : "%u", t->sizes[i]);
        if (m > 0) *pos += (size_t)m;
    }
    int e = snprintf(dst + *pos, cap - *pos, "]}");
    if (e > 0) *pos += (size_t)e;
}

void *vn_load(const char *nb_path) {
    FILE *f = fopen(nb_path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    void *nb = malloc((size_t)sz);
    if (!nb || fread(nb, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(nb); return NULL; }
    fclose(f);

    if (!g_init) {
        if (vip_init() != VIP_SUCCESS) { free(nb); return NULL; }
        g_init = 1;
    }
    Net *n = (Net *)calloc(1, sizeof(Net));
    if (!n) { free(nb); return NULL; }
    if (vip_create_network(nb, (uint32_t)sz, VIP_CREATE_NETWORK_FROM_MEMORY, &n->net) != VIP_SUCCESS) {
        free(nb); free(n); return NULL;
    }
    free(nb);

    if (vip_query_network(n->net, VIP_NETWORK_PROP_INPUT_COUNT, &n->nin) != VIP_SUCCESS ||
        vip_query_network(n->net, VIP_NETWORK_PROP_OUTPUT_COUNT, &n->nout) != VIP_SUCCESS) {
        free(n); return NULL;
    }
    if (n->nin < 1 || n->nin > MAX_IO || n->nout < 1 || n->nout > MAX_IO) { free(n); return NULL; }

    for (uint32_t i = 0; i < n->nin; i++) if (make_tensor(n->net, 0, i, &n->in[i])) return NULL;
    for (uint32_t i = 0; i < n->nout; i++) if (make_tensor(n->net, 1, i, &n->out[i])) return NULL;

    if (vip_prepare_network(n->net) != VIP_SUCCESS) { fprintf(stderr, "vnpu: prepare fail\n"); return NULL; }
    for (uint32_t i = 0; i < n->nin; i++) {
        if (vip_set_input(n->net, i, n->in[i].buf) != VIP_SUCCESS) return NULL;
    }
    for (uint32_t i = 0; i < n->nout; i++) {
        if (vip_set_output(n->net, i, n->out[i].buf) != VIP_SUCCESS) return NULL;
    }

    size_t pos = 0;
    int k = snprintf(n->info_json, sizeof(n->info_json), "{\"nin\":%u,\"nout\":%u,\"inputs\":[", n->nin, n->nout);
    pos = (size_t)k;
    for (uint32_t i = 0; i < n->nin; i++) {
        if (i) n->info_json[pos++] = ',';
        append_tensor_json(n->info_json, sizeof(n->info_json), &pos, &n->in[i]);
    }
    int m = snprintf(n->info_json + pos, sizeof(n->info_json) - pos, "],\"outputs\":[");
    pos += (size_t)m;
    for (uint32_t i = 0; i < n->nout; i++) {
        if (i) n->info_json[pos++] = ',';
        append_tensor_json(n->info_json, sizeof(n->info_json), &pos, &n->out[i]);
    }
    snprintf(n->info_json + pos, sizeof(n->info_json) - pos, "]}");
    return n;
}

const char *vn_info_json(void *ctx) { return ((Net *)ctx)->info_json; }
void *vn_in_ptr(void *ctx, int i) { return ((Net *)ctx)->in[i].ptr; }
void *vn_out_ptr(void *ctx, int i) { return ((Net *)ctx)->out[i].ptr; }

int vn_run(void *ctx) {
    Net *n = (Net *)ctx;
    for (uint32_t i = 0; i < n->nin; i++) vip_flush_buffer(n->in[i].buf, VIP_BUFFER_OPER_TYPE_FLUSH);
    if (vip_run_network(n->net) != VIP_SUCCESS) return -1;
    for (uint32_t i = 0; i < n->nout; i++) vip_flush_buffer(n->out[i].buf, VIP_BUFFER_OPER_TYPE_INVALIDATE);
    return 0;
}

void vn_free(void *ctx) {
    Net *n = (Net *)ctx;
    if (!n) return;
    for (uint32_t i = 0; i < n->nin; i++) {
        vip_unmap_buffer(n->in[i].buf);
        vip_destroy_buffer(n->in[i].buf);
    }
    for (uint32_t i = 0; i < n->nout; i++) {
        vip_unmap_buffer(n->out[i].buf);
        vip_destroy_buffer(n->out[i].buf);
    }
    vip_finish_network(n->net);
    vip_destroy_network(n->net);
    free(n);
}
