/* Host-only 500 Hz motor plant and bridge. This translation unit has no HAL. */
#ifndef SIMULATOR_ONLY
#error Build this file only with the desktop arena
#endif
#include "../motion.h"
#include <math.h>
#include <string.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef struct {
    Car car;
    float wheel[4], fraction[4];
    uint16_t counts[4];
    uint32_t now;
} Plant;
static Plant plant[2];

EXPORT int sim_init(int idx, float x, float y, float yaw) {
    Plant *p = &plant[idx];
    memset(p, 0, sizeof *p);
    Config cfg = {.r=.0325f, .k=.185f, .ky=.94f, .limit=16, .verified=true};
    for (int j=0; j<4; ++j) {
        cfg.cpr[j]=1800; cfg.free_rad[j]=26;
        cfg.enc[j]=1; cfg.polarity[j]=1;
    }
    return arm(&p->car, cfg, (Vec){x*.001f,y*.001f,yaw}, p->counts, 0);
}

EXPORT int sim_rx(int idx, const uint8_t *packet) {
    Plant *p=&plant[idx];
    return receive(&p->car, packet, 21, p->now);
}

EXPORT int sim_step(int idx, float gyro, float *out) {
    Plant *p=&plant[idx];
    for (int j=0; j<5; ++j) {
        for (int i=0; i<4; ++i) {
            p->fraction[i]+=p->wheel[i]*.002f*1800/6.283185307f;
            int n=(int)roundf(p->fraction[i]);
            p->fraction[i]-=n;
            p->counts[i]=(uint16_t)(p->counts[i]+n);
        }
        p->now+=2;
        Outputs o=step(&p->car, p->counts, gyro, p->now, true);
        for (int i=0; i<4; ++i) {
            Pins k=o.motor[i];
            float speed=o.stby ? (k.in1-k.in2)*k.pwm*26 : 0;
            p->wheel[i]+=.08f*(speed-p->wheel[i]);
        }
    }
    float *w=p->wheel;
    out[0]=8.125f*(w[0]+w[1]+w[2]+w[3]);
    out[1]=8.125f*.94f*(-w[0]+w[1]+w[2]-w[3]);
    out[2]=8.125f*(-w[0]+w[1]-w[2]+w[3])/185;
    out[3]=1000*p->car.pose.x;
    out[4]=1000*p->car.pose.y;
    out[5]=p->car.pose.w;
    for(int i=0;i<4;++i)out[6+i]=w[i];
    return p->car.armed;
}
