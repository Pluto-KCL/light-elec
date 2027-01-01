/* C99 core, units m, s, rad, +X forward, +Y left, +yaw CCW. Wheels FL FR RL RR. */
#ifndef B2_MOTION_H
#define B2_MOTION_H
#include <stdbool.h>
#include <stdint.h>
/* V2 pose innovation. Keep in sync with protocol.POSE_GAIN on the X5. */
#define POSE_GAIN 0.30f
typedef struct {float x,y,w;} Vec; /* pose: w is yaw, velocity: w is yaw rate */
typedef struct {
 float r,k,ky,cpr[4],free_rad[4],limit;
 int polarity[4],enc[4];
 bool verified;
} Config;
typedef struct {float rpm_rad,i; int last; unsigned wait;} PI;
typedef struct {uint8_t in1,in2; float pwm;} Pins;
typedef struct {bool stby; Pins motor[4];} Outputs;
typedef struct {
 Config cfg; Vec pose,target,cmd; PI loop[4]; uint16_t prev[4],seq,frame_age;
 uint32_t tick_ms,last_rx; uint8_t mode,phase; bool armed,has_rx;
} Car;
uint16_t crc16(const uint8_t *p,unsigned n);
bool arm(Car *c, Config cfg, Vec start, const uint16_t counts[4], uint32_t now);
void halt(Car *c);
bool receive(Car *c,const uint8_t *p,unsigned n,uint32_t now);
unsigned report(const Car *c,uint8_t frame[17]);
Outputs step(Car *c,const uint16_t counts[4],float gyro_z,uint32_t now,bool safe);
#endif
