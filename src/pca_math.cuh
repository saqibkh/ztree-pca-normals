#pragma once
#include <cuda_runtime.h>
#ifndef _USE_MATH_DEFINES
#  define _USE_MATH_DEFINES
#endif
#include <math.h>

// Eigenvalues of 3x3 symmetric matrix stored as upper triangle:
// A = [[a,b,c],[b,d,e],[c,e,f]], returned sorted l1 <= l2 <= l3.
__device__ inline void sym3_eigenvalues(
    float a, float b, float c,
    float d, float e, float f,
    float& l1, float& l2, float& l3)
{
    float p1 = b*b + c*c + e*e;
    if (p1 < 1e-12f) {
        float vals[3] = {a, d, f};
        if (vals[0] > vals[1]) { float t=vals[0]; vals[0]=vals[1]; vals[1]=t; }
        if (vals[1] > vals[2]) { float t=vals[1]; vals[1]=vals[2]; vals[2]=t; }
        if (vals[0] > vals[1]) { float t=vals[0]; vals[0]=vals[1]; vals[1]=t; }
        l1=vals[0]; l2=vals[1]; l3=vals[2];
        return;
    }
    float q  = (a + d + f) / 3.f;
    float a2 = a - q, d2 = d - q, f2 = f - q;
    float p2 = a2*a2 + d2*d2 + f2*f2 + 2.f*p1;
    float p  = sqrtf(p2 / 6.f);

    float Bxx = a2/p, Bxy = b/p, Bxz = c/p;
    float Byy = d2/p, Byz = e/p, Bzz = f2/p;

    float r = (Bxx*(Byy*Bzz - Byz*Byz)
              - Bxy*(Bxy*Bzz - Byz*Bxz)
              + Bxz*(Bxy*Byz - Byy*Bxz)) * 0.5f;

    float phi;
    if      (r <= -1.f) phi = (float)M_PI / 3.f;
    else if (r >=  1.f) phi = 0.f;
    else                phi = acosf(r) / 3.f;

    l1 = q + 2.f * p * cosf(phi + (float)(2.0 * M_PI / 3.0));
    l3 = q + 2.f * p * cosf(phi);
    l2 = 3.f * q - l1 - l3;
}

// Eigenvector for eigenvalue lambda of 3x3 symmetric A (cofactor method).
__device__ inline void sym3_eigenvec(
    float a, float b, float c,
    float d, float e, float f,
    float lambda,
    float& vx, float& vy, float& vz)
{
    float r0x = a - lambda, r0y = b,          r0z = c;
    float r1x = b,          r1y = d - lambda, r1z = e;
    float r2x = c,          r2y = e,          r2z = f - lambda;

    float cx = r0y*r1z - r0z*r1y;
    float cy = r0z*r1x - r0x*r1z;
    float cz = r0x*r1y - r0y*r1x;
    float len2 = cx*cx + cy*cy + cz*cz;

    // Relative threshold: degenerate iff |r0 × r1| < 1e-5 * |r0| * |r1|.
    // Absolute 1e-20 fails for small-scale data (e.g. LIDAR at millimetre scale
    // where C ~ 1e-5 m² → cofactor magnitude ~ 1e-21, below the old threshold).
    float rn0 = r0x*r0x + r0y*r0y + r0z*r0z;
    float rn1 = r1x*r1x + r1y*r1y + r1z*r1z;
    float rn2 = r2x*r2x + r2y*r2y + r2z*r2z;
    if (len2 < 1e-10f * rn0 * rn1) {
        cx = r0y*r2z - r0z*r2y;
        cy = r0z*r2x - r0x*r2z;
        cz = r0x*r2y - r0y*r2x;
        len2 = cx*cx + cy*cy + cz*cz;
        if (len2 < 1e-10f * rn0 * rn2) {
            cx = r1y*r2z - r1z*r2y;
            cy = r1z*r2x - r1x*r2z;
            cz = r1x*r2y - r1y*r2x;
            len2 = cx*cx + cy*cy + cz*cz;
            if (len2 < 1e-10f * rn1 * rn2) { vx = 1.f; vy = 0.f; vz = 0.f; return; }
        }
    }
    float inv_len = rsqrtf(len2);
    vx = cx * inv_len;
    vy = cy * inv_len;
    vz = cz * inv_len;
}
