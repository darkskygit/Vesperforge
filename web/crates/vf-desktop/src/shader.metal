// 2D SDF and 2-pass blur shaders for vf-desktop.
// Rounded-box Gaussian shadow adapts Evan Wallace's analytic rounded rectangle shadow
// integral (madebyevan.com/shaders/fast-rounded-rectangle-shadows, CC0 / public domain).
#include <metal_stdlib>
using namespace metal;

struct Prim {
    float4 bounds, rect, clip, color0, color1, uv, p0, p1;
    uint kind, flags, stop_offset, stop_count;
};
struct GradStop { float4 color; float offset; float3 _pad; };
struct VertOut { float4 pos [[position]]; float2 px, uv; uint iid [[flat]]; };
struct BlurParams { float2 dir; float sigma, _pad; };

static float4 premul(float4 c) {
    return float4(c.rgb * c.a, c.a);
}

static float sdf_rr(float2 p, float4 r, float rad) {
    float2 h = r.zw * 0.5, q = abs(p - (r.xy + h)) - h + clamp(rad, 0.0, min(h.x, h.y));
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - clamp(rad, 0.0, min(h.x, h.y));
}

static float2 erf_vec2(float2 x) {
    float2 s = sign(x), a = abs(x), t = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    t *= t;
    return s - s / (t * t);
}

static float rounded_box_shadow(float2 p, float4 r, float rad, float sigma) {
    float2 hs = r.zw * 0.5, rel = p - (r.xy + hs);
    float corner = clamp(rad, 0.0, min(hs.x, hs.y));
    if (sigma < 0.25) return clamp(0.5 - sdf_rr(p, r, corner), 0.0, 1.0);
    float low = max(rel.y - hs.y, -3.0 * sigma), high = min(rel.y + hs.y, 3.0 * sigma);
    if (high <= low) return 0.0;
    float step = (high - low) * 0.25, inv_s = 1.0 / (sqrt(2.0 * M_PI_F) * sigma), sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        float y = low + (float(i) + 0.5) * step;
        float delta = min(hs.y - corner - abs(rel.y - y), 0.0);
        float curved = hs.x - corner + sqrt(max(0.0, corner * corner - delta * delta));
        float2 ig = 0.5 + 0.5 * erf_vec2((rel.x + float2(-curved, curved)) * (0.70710678 / sigma));
        sum += (ig.y - ig.x) * exp(-0.5 * (y * y) / (sigma * sigma)) * inv_s * step;
    }
    return clamp(sum, 0.0, 1.0);
}

static float dash_mask(float2 p, float4 r, float rad, float dpr) {
    float2 h = r.zw * 0.5, rel = p - (r.xy + h);
    float rr = clamp(rad, 0.0, min(h.x, h.y)), tx = max(0.0, h.x - rr), ty = max(0.0, h.y - rr), arc = 0.5 * M_PI_F * rr, s = 0.0;
    if (rel.y <= -ty && abs(rel.x) <= tx) s = rel.x + tx;
    else if (rel.x > tx && rel.y < -ty) s = 2.0 * tx + atan2(rel.x - tx, -ty - rel.y) * rr;
    else if (rel.x >= tx && abs(rel.y) <= ty) s = 2.0 * tx + arc + (rel.y + ty);
    else if (rel.x > tx && rel.y > ty) s = 2.0 * tx + arc + 2.0 * ty + atan2(rel.y - ty, rel.x - tx) * rr;
    else if (rel.y >= ty && abs(rel.x) <= tx) s = 2.0 * tx + 2.0 * arc + 2.0 * ty + (tx - rel.x);
    else if (rel.x < -tx && rel.y > ty) s = 4.0 * tx + 2.0 * arc + 2.0 * ty + atan2(-tx - rel.x, rel.y - ty) * rr;
    else if (rel.x <= -tx && abs(rel.y) <= ty) s = 4.0 * tx + 3.0 * arc + 2.0 * ty + (ty - rel.y);
    else s = 4.0 * tx + 3.0 * arc + 4.0 * ty + atan2(-ty - rel.y, -tx - rel.x) * rr;
    float m = fmod(max(0.0, s / max(dpr, 1.0)), 7.0), e = 0.5 / max(dpr, 1.0);
    return max(smoothstep(-e, e, m) * (1.0 - smoothstep(4.0 - e, 4.0 + e, m)), smoothstep(7.0 - e, 7.0 + e, m));
}

vertex VertOut prim_vert(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device Prim *prims [[buffer(0)]], constant float2 &vp [[buffer(1)]]) {
    const float2 corners[6] = { {0,0}, {1,0}, {0,1}, {1,0}, {1,1}, {0,1} };
    float2 c = corners[vid];
    const device Prim &pr = prims[iid];
    float2 lo = max(pr.bounds.xy, pr.clip.xy - 1.0);
    float2 hi = min(pr.bounds.xy + pr.bounds.zw, pr.clip.zw + 1.0);
    if (any(hi <= lo)) {
        return { float4(-2.0, -2.0, 0.0, 1.0), float2(0.0), float2(0.0), iid };
    }
    float2 px = mix(lo, hi, c);
    float2 t = (px - pr.bounds.xy) / max(pr.bounds.zw, 1e-4);
    return { float4(px.x / vp.x * 2.0 - 1.0, 1.0 - px.y / vp.y * 2.0, 0.0, 1.0), px, mix(pr.uv.xy, pr.uv.zw, t), iid };
}

fragment float4 prim_frag(VertOut in [[stage_in]], const device Prim *prims [[buffer(0)]], const device GradStop *stops [[buffer(2)]],
                          texture2d<float> gray_tex [[texture(0)]], texture2d<float> color_tex [[texture(1)]],
                          sampler lin_s [[sampler(0)]], sampler near_s [[sampler(1)]]) {
    const device Prim &pr = prims[in.iid];
    float2 p = in.px;
    float clip = clamp(min(p.x - pr.clip.x, pr.clip.z - p.x) + 0.5, 0.0, 1.0) * clamp(min(p.y - pr.clip.y, pr.clip.w - p.y) + 0.5, 0.0, 1.0);
    if (clip <= 0.0) return float4(0.0);
    float4 col = pr.color0;
    float cov = 1.0;
    if (pr.kind == 0u) {
        cov = clamp(0.5 - sdf_rr(p, pr.rect, pr.p0.x), 0.0, 1.0);
    } else if (pr.kind == 1u) {
        cov = clamp(0.5 - (abs(sdf_rr(p, pr.rect, pr.p0.x)) - pr.p0.y * 0.5), 0.0, 1.0);
        if ((pr.flags & 1u) != 0u) cov *= dash_mask(p, pr.rect, pr.p0.x, pr.p0.z);
    } else if (pr.kind == 2u) {
        float2 a = pr.rect.xy, ab = pr.rect.zw - a;
        float len = length(ab);
        if (len < 1e-4) return float4(0.0);
        float2 dir = ab / len, rel = p - a;
        cov = clamp(0.5 - max(abs(dot(rel, dir) - len * 0.5) - len * 0.5, abs(rel.x * -dir.y + rel.y * dir.x) - pr.p0.y * 0.5), 0.0, 1.0);
    } else if (pr.kind == 3u) {
        float2 gsz = float2(gray_tex.get_width(), gray_tex.get_height());
        cov = gray_tex.sample(lin_s, in.uv / gsz).r;
    } else if (pr.kind == 4u) {
        float2 tuv = ((pr.flags & 32u) != 0u)
            ? (in.uv / float2(color_tex.get_width(), color_tex.get_height()))
            : in.uv;
        float4 t = ((pr.flags & 2u) != 0u) ? color_tex.sample(near_s, tuv) : color_tex.sample(lin_s, tuv);
        float m = (((pr.flags & 4u) != 0u) ? clamp(0.5 - sdf_rr(p, pr.rect, pr.p0.x), 0.0, 1.0) : 1.0) * clip * pr.color0.a;
        return ((pr.flags & 8u) != 0u) ? (t * m) : float4(t.rgb * (t.a * m), t.a * m);
    } else if (pr.kind == 5u) {
        cov = rounded_box_shadow(p, float4(pr.rect.x, pr.rect.y + pr.p0.w, pr.rect.zw), pr.p0.x, pr.p0.y) * clamp(0.5 + sdf_rr(p, pr.rect, pr.p0.x), 0.0, 1.0);
    } else if (pr.kind == 6u) {
        float2 v = pr.p1.zw - pr.p1.xy;
        float t = clamp(dot(p - pr.p1.xy, v) / max(dot(v, v), 1e-6), 0.0, 1.0);
        float4 pm;
        if (pr.stop_count == 0u) {
            pm = mix(premul(pr.color0), premul(pr.color1), t);
        } else {
            GradStop s0 = stops[pr.stop_offset];
            pm = premul(s0.color);
            if (t > s0.offset) {
                for (uint i = 1u; i < pr.stop_count; ++i) {
                    GradStop s1 = stops[pr.stop_offset + i];
                    if (t <= s1.offset || i + 1u == pr.stop_count) {
                        float f = clamp((t - s0.offset) / max(s1.offset - s0.offset, 1e-6), 0.0, 1.0);
                        pm = mix(premul(s0.color), premul(s1.color), f);
                        break;
                    }
                    s0 = s1;
                }
            }
        }
        cov = clamp(0.5 - sdf_rr(p, pr.rect, pr.p0.x), 0.0, 1.0);
        return pm * (cov * clip);
    } else if (pr.kind == 7u) {
        float bw = pr.p0.y, c_out = clamp(0.5 - sdf_rr(p, pr.rect, pr.p0.x), 0.0, 1.0);
        cov = (pr.rect.z > 2.0 * bw && pr.rect.w > 2.0 * bw)
            ? c_out * (1.0 - clamp(0.5 - sdf_rr(p, float4(pr.rect.xy + bw, pr.rect.zw - 2.0 * bw), max(0.0, pr.p0.x - bw)), 0.0, 1.0)) : c_out;
        if ((pr.flags & 16u) != 0u) {
            col = (p.y < pr.rect.y + bw) ? pr.color0 : pr.color1;
            return premul(col) * (cov * clip);
        }
        float t = clamp((p.y - pr.rect.y) / max(pr.rect.w, 1e-4), 0.0, 1.0);
        return mix(premul(pr.color0), premul(pr.color1), t) * (cov * clip);
    } else if (pr.kind == 8u) {
        float2 rel = p - pr.rect.xy;
        float r = pr.rect.z, start = pr.rect.w, sweep = pr.p0.w, hw = pr.p0.y * 0.5, d = 0.0;
        if (abs(sweep) >= 6.2830) { d = abs(length(rel) - r) - hw; }
        else {
            float mid = start + sweep * 0.5, ha = abs(sweep) * 0.5, cm = cos(mid), sm = sin(mid);
            float2 rp = float2(rel.x * cm + rel.y * sm, abs(-rel.x * sm + rel.y * cm));
            d = (atan2(rp.y, rp.x) <= ha) ? (abs(length(rp) - r) - hw) : (length(rp - float2(r * cos(ha), r * sin(ha))) - hw);
        }
        cov = clamp(0.5 - d, 0.0, 1.0);
    } else if (pr.kind == 9u) {
        float2 c = pr.rect.xy;
        float r = pr.rect.z, fill = pr.rect.w, w = pr.p0.y, dist = length(p - c), a_f = 0.0, a_r = 0.0;
        if (fill > 0.0) {
            float cf = clamp(0.5 - (dist - r), 0.0, 1.0);
            if (fill < 1.0) cf *= clamp(c.x - r + 2.0 * r * fill - p.x + 0.5, 0.0, 1.0);
            a_f = col.a * cf;
        }
        if (fill < 1.0 && w > 0.0) a_r = col.a * clamp(0.5 - (abs(dist - max(0.0, r - w * 0.5)) - w * 0.5), 0.0, 1.0);
        float a = (a_f + a_r * (1.0 - a_f)) * clip;
        return float4(col.rgb * a, a);
    }
    float a = col.a * cov * clip;
    return float4(col.rgb * a, a);
}

vertex VertOut blur_vert(uint vid [[vertex_id]]) {
    const float2 pts[3] = { {-1,-1}, {3,-1}, {-1,3} };
    float2 p = pts[vid];
    return { float4(p, 0.0, 1.0), 0.0, float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5), 0u };
}

fragment float4 blur_frag(VertOut in [[stage_in]], constant BlurParams &bp [[buffer(0)]],
                          texture2d<float> src [[texture(0)]], sampler lin_s [[sampler(0)]]) {
    float s = max(bp.sigma, 0.5), step = max(1.0, s * 0.5), wsum = 0.0;
    float4 acc = 0.0;
    for (int i = -4; i <= 4; ++i) {
        float off = float(i) * step, w = exp(-0.5 * (off * off) / (s * s));
        acc += src.sample(lin_s, clamp(in.uv + bp.dir * off, 0.0, 1.0)) * w;
        wsum += w;
    }
    return acc / max(wsum, 1e-6);
}
