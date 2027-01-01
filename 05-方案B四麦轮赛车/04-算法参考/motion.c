/* Reference only, no GPIO writes. C99. Body +x forward, +y left, +yaw CCW.
   Order FL FR RL RR. Includes small executable tests when compiled with -DTEST. */
#include <stdint.h>
#include <math.h>
#include <stdbool.h>
#define K 0.185f
#define R 0.030f
#define DT 0.005f
#define CPR 1632.67f
#define MAX_RAD 16.0f
typedef struct {float x,y,w;} Twist;
typedef struct {float integ,speed; int direction;} Loop;
typedef struct {float duty_a; unsigned level_b;} Pins;
typedef struct {Twist cmd;uint32_t stamp;uint16_t seq;bool valid;} Link;
static float clip(float a,float m){return fmaxf(-m,fminf(m,a));}
float inverse(Twist v,float t[4]){
 float k=K*v.w;
 t[0]=(v.x-v.y-k)/R;t[1]=(v.x+v.y+k)/R;
 t[2]=(v.x+v.y-k)/R;t[3]=(v.x-v.y+k)/R;
 float scale=1;
 for(int i=0;i<4;i++)scale=fmaxf(scale,fabsf(t[i])/MAX_RAD);
 for(int i=0;i<4;i++)t[i]/=scale;
 return scale;
}
Twist forward(const float t[4]){
 return (Twist){R*(t[0]+t[1]+t[2]+t[3])/4,
 R*(-t[0]+t[1]+t[2]-t[3])/4,R*(-t[0]+t[1]-t[2]+t[3])/(4*K)};
}
float ticks_to_speed(uint16_t now,uint16_t prev,int sign){
 int32_t a=(uint16_t)(now-prev);
 if(a>=32768)a-=65536;
 return sign*a*6.283185307f/(DT*CPR);
}
/* Input rad/s. Gains only for an unloaded initial trial. free_rad_s is measured
   NO-LOAD speed (rad/s), positive at current voltage. */
float regulate(Loop *q,float target,float raw,float free_rad_s,bool enable){
 if(!enable||!isfinite(target)||!isfinite(raw)||!isfinite(free_rad_s)||free_rad_s<1){
  *q=(Loop){0};return 0;
 }
 q->speed+=0.35f*(raw-q->speed);
 if(fabsf(target)<0.05f){q->integ=0;return 0;}
 float e=target-q->speed;
 float u=target/free_rad_s+0.018f*e+q->integ;
 if(fabsf(u)<0.90f||u*e<0)q->integ=clip(q->integ+0.15f*DT*e,0.28f);
 return clip(u,0.90f);
}
/* MDD3A table 3. Add a full brake tick before changing sign.
   Hardware must coordinate B and PWM updates; never write B alone while moving. */
Pins bridge(Loop *q,float u){
 if(!isfinite(u))u=0;
 u=clip(u,0.90f);
 int d=(u>0)-(u<0);
 if(!d||q->direction*d<0){
  q->direction=0;q->integ=0;return (Pins){0,0};
 }
 q->direction=d;
 return d>0?(Pins){u,0}:(Pins){1+u,1};
}
uint16_t crc16(const uint8_t *p,unsigned n){
 uint16_t c=0xffff;
 while(n--){
  c^=(uint16_t)(*p++)<<8;
  for(int j=0;j<8;j++)c=(uint16_t)((c&0x8000)?(c<<1)^0x1021:c<<1);
 }
 return c;
}
static uint16_t le(const uint8_t *p){return (uint16_t)(p[0]+256u*p[1]);}
static int signed16(const uint8_t *p){int n=le(p);return n>=32768?n-65536:n;}
/* 13-byte little-endian command. Outer state machine MUST latch faults, 
   flush serial queue and explicitly re-arm after a safety stop. */
bool receive(Link *s,const uint8_t *p,unsigned n,uint32_t ms){
 if(n!=13||p[0]!=0xa5||p[1]!=0x5a||crc16(p,11)!=le(p+11))return false;
 uint16_t seq=le(p+2),delta=(uint16_t)(seq-s->seq);
 if(s->valid&&(delta==0||delta>=32768))return false;
 if(p[10]!=1){s->valid=false;s->cmd=(Twist){0};return false;}
 Twist a={signed16(p+4)*0.001f,signed16(p+6)*0.001f,signed16(p+8)*0.001f};
 if(fabsf(a.x)>0.6f||fabsf(a.y)>0.6f||fabsf(a.w)>2.1f){s->valid=false;return false;}
 *s=(Link){a,ms,seq,true};return true;
}
bool ready(const Link *s,uint32_t ms,bool armed,bool estop){
 return armed&&!estop&&s->valid&&(uint32_t)(ms-s->stamp)<120;
}
#ifdef TEST
#include <stdio.h>
#include <assert.h>
int main(void){
 float t[4];
 for(int i=-5;i<=5;i++)for(int j=-5;j<=5;j++)for(int k=-3;k<=3;k++){
  Twist v={i*.1f,j*.1f,k*.5f};
  float s=inverse(v,t);Twist z=forward(t);
  assert(fabsf(z.x*s-v.x)<1e-5f&&fabsf(z.y*s-v.y)<1e-5f&&fabsf(z.w*s-v.w)<1e-5f);
  for(int l=0;l<4;l++)assert(fabsf(t[l])<=MAX_RAD+.0001f);
 }
 inverse((Twist){0,.12f,0},t);assert(t[0]<0&&t[1]>0&&t[2]>0&&t[3]<0);
 assert(ticks_to_speed(2,65534,1)>0&&ticks_to_speed(65534,2,1)<0);
 Loop q={0};Pins a=bridge(&q,.3f);assert(a.level_b==0&&a.duty_a>0);
 a=bridge(&q,-.3f);assert(a.level_b==0&&a.duty_a==0);
 a=bridge(&q,-.3f);assert(a.level_b==1&&fabsf(a.duty_a-.7f)<1e-5f);
 assert(regulate(&q,10,0,22,false)==0);assert(fabsf(regulate(&q,16,-80,22,true))<=.901f);
 assert(crc16((const uint8_t*)"123456789",9)==0x29b1);
 uint8_t packet[13]={0xa5,0x5a,1,0,200,0,156,255,0,0,1};
 uint16_t c=crc16(packet,11);packet[11]=(uint8_t)c;packet[12]=(uint8_t)(c>>8);
 Link r={0};assert(receive(&r,packet,13,10));assert(fabsf(r.cmd.y+.1f)<.0001f);
 assert(!receive(&r,packet,13,50));assert(ready(&r,129,true,false));assert(!ready(&r,130,true,false));
 assert(!ready(&r,100,true,true));packet[2]++;assert(!receive(&r,packet,13,88));
 printf("847 twists, wrap, bridge, PI, watchdog and CRC passed. Packet CRC=%04X\n",c);
 return 0;
}
#endif
