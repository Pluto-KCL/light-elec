/* STM32F407VE + TB6612, portable core. External hardware inhibit/timeout required.
   Run step every 2 ms. Feed only fresh gyro data (bias removed). Serialize all calls. */
#include "motion.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define TAU 6.28318530718f
#define DT .002f
static float clip(float a,float cap){return fminf(cap,fmaxf(-cap,a));}
static float wrap(float a){return remainderf(a,TAU);}
static bool finite3(Vec v){return isfinite(v.x)&&isfinite(v.y)&&isfinite(v.w);}
static bool config_ok(Config p){
 if(!p.verified||!(p.r>.005f&&p.r<.12f&&p.k>.03f&&p.k<.3f&&p.ky>.3f&&p.ky<2&&p.limit>0&&p.limit<=40))return false;
 for(int j=0;j<4;j++){
  if(!(p.cpr[j]>0&&p.cpr[j]<100000&&p.free_rad[j]>=p.limit&&p.free_rad[j]<300))return false;
  if((p.polarity[j]!=1&&p.polarity[j]!=-1)||(p.enc[j]!=1&&p.enc[j]!=-1))return false;
 }
 return true;
}
void halt(Car *c){
 c->mode=0;c->armed=false;c->has_rx=false;c->cmd=(Vec){0};
 memset(c->loop,0,sizeof c->loop);
}
bool arm(Car *c,Config p,Vec start,const uint16_t counts[4],uint32_t now){
 *c=(Car){0};
 if(!config_ok(p)||!finite3(start)||fabsf(start.x)>1.5f||fabsf(start.y)>1.0f)return false;
 c->cfg=p;c->pose=start;c->tick_ms=now;c->last_rx=now;c->armed=true;
 memcpy(c->prev,counts,sizeof c->prev);return true;
}
static float inverse(Config a,Vec v,float t[4]){
 float u=v.y/a.ky,b=a.k*v.w;
 t[0]=(v.x-u-b)/a.r;t[1]=(v.x+u+b)/a.r;
 t[2]=(v.x+u-b)/a.r;t[3]=(v.x-u+b)/a.r;
 float s=1;
 for(int i=0;i<4;i++)s=fmaxf(s,fabsf(t[i])/a.limit);
 for(int i=0;i<4;i++)t[i]/=s;
 return s;
}
static Vec forward(Config a,const float d[4]){
 float b=a.r*.25f;
 return (Vec){b*(d[0]+d[1]+d[2]+d[3]),a.ky*b*(-d[0]+d[1]+d[2]-d[3]),b*(-d[0]+d[1]-d[2]+d[3])/a.k};
}
static Vec position(Vec cur,Vec dest){
 float dx=dest.x-cur.x,dy=dest.y-cur.y,t=cur.w;
 float d=hypotf(dx,dy),da=wrap(dest.w-t);
 float s=(d<.012f||fabsf(da)>.65f)?0:fminf(1.6f,.32f/d);
 return (Vec){s*(cosf(t)*dx+sinf(t)*dy),s*(-sinf(t)*dx+cosf(t)*dy),fabsf(da)<.025f?0:clip(2.4f*da,1.25f)};
}
static Pins drive(PI *l,float goal,float free_rad,int polarity){
 /* zero output uses STBY high, IN1=IN2=0 and PWM=1 (coast). */
 Pins coast={0,0,1};
 if(fabsf(goal)<.05f){l->i=0;l->wait=0;return coast;}
 float e=goal-l->rpm_rad;
 float raw=goal/free_rad+.016f*e+l->i;
 if(fabsf(raw)<.80f||raw*e<0)l->i=clip(l->i+.10f*DT*e,.20f);
 float u=clip(raw,.80f);
 if(u*goal<=0){l->i=0;l->wait=0;return coast;}
 int dir=(u>0?1:-1)*polarity;
 if(l->last&&l->last!=dir){
  l->i=0;
  if(fabsf(l->rpm_rad)>.8f){l->wait=0;return coast;}
  if(++l->wait<4)return coast;
 }
 l->wait=0;l->last=dir;
 return (Pins){dir>0,dir<0,fabsf(u)};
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

/* V2 A5 B2 seq mode target[3] delta[3] frame_age_ms crc16.
   bit7: apply ONE new body-pose innovation in world frame, already latency-compensated.
   valid mode=1 body twist, mode=2 field target. 0 stops and latches. */
bool receive(Car *c,const uint8_t *p,unsigned n,uint32_t now){
 if(!c->armed||n!=21||p[0]!=0xa5||p[1]!=0xb2||crc16(p,19)!=le(p+19))return false;
 if((p[4]&127)==0){halt(c);return false;}
 uint16_t seq=le(p+2),delta=(uint16_t)(seq-c->seq);
 if((now-c->last_rx)>=120){halt(c);return false;}
 if(c->has_rx&&(!delta||delta>=32768))return false;
 int mode=p[4]&127;
 int tx=signed16(p+5),ty=signed16(p+7),tw=signed16(p+9);
 Vec t={tx*.001f,ty*.001f,tw*.001f};
 if(le(p+17)>150||(mode!=1&&mode!=2)||
  (mode==1&&(hypotf(tx,ty)>600||abs(tw)>2099))||
  (mode==2&&(abs(tx)>1500||abs(ty)>1000||abs(tw)>3142))){
  halt(c);return false;
 }
 if(p[4]&128){
  int dx=signed16(p+11),dy=signed16(p+13),da=signed16(p+15);
  float x=dx*.001f,y=dy*.001f,a=da*.001f;
  if(hypotf(dx,dy)>120||abs(da)>149){halt(c);return false;}
  c->pose.x+=POSE_GAIN*x;c->pose.y+=POSE_GAIN*y;c->pose.w=wrap(c->pose.w+POSE_GAIN*a);
 }
 c->frame_age=le(p+17);c->seq=seq;c->mode=(uint8_t)mode;c->target=t;c->last_rx=now;c->has_rx=true;return true;
}
static void put16(uint8_t *p,uint16_t x){p[0]=(uint8_t)x;p[1]=(uint8_t)(x>>8);}
unsigned report(const Car *c,uint8_t f[17]){
 f[0]=0x5a;f[1]=0xb2;put16(f+2,c->seq);
 put16(f+4,(uint16_t)c->tick_ms);put16(f+6,(uint16_t)(c->tick_ms>>16));
 put16(f+8,(uint16_t)lroundf(clip(c->pose.x,32)*1000));
 put16(f+10,(uint16_t)lroundf(clip(c->pose.y,32)*1000));
 put16(f+12,(uint16_t)lroundf(wrap(c->pose.w)*1000));
 f[14]=c->armed?(uint8_t)(128|c->mode):0;put16(f+15,crc16(f,15));return 17;
}
Outputs step(Car *c,const uint16_t cnt[4],float z,uint32_t now,bool safe){
 Outputs out={0};
 uint32_t ms=now-c->tick_ms;
 if(!safe||!c->armed||!isfinite(z)||fabsf(z)>12||ms!=2||
    (now-c->last_rx)>=120||(now-c->last_rx)+c->frame_age>150){
  halt(c);return out;
 }
 c->tick_ms=now;
 float dr[4];
 for(int i=0;i<4;i++){
  int d=(uint16_t)(cnt[i]-c->prev[i]);c->prev[i]=cnt[i];
  if(d>=32768)d-=65536;
  dr[i]=(float)(d*c->cfg.enc[i])*TAU/c->cfg.cpr[i];
  if(fabsf(dr[i])>2*DT*c->cfg.free_rad[i]+2*TAU/c->cfg.cpr[i]){halt(c);return out;}
  c->loop[i].rpm_rad+=.18f*(dr[i]/DT-c->loop[i].rpm_rad);
 }
 Vec b=forward(c->cfg,dr);float mid=c->pose.w+z*DT*.5f;
 c->pose.x+=cosf(mid)*b.x-sinf(mid)*b.y;
 c->pose.y+=sinf(mid)*b.x+cosf(mid)*b.y;
 c->pose.w=wrap(c->pose.w+z*DT);
 if(!finite3(c->pose)||fabsf(c->pose.x)>1.65f||fabsf(c->pose.y)>1.15f){halt(c);return out;}
 if(!c->has_rx)return out;
 if(c->phase==0){
  Vec ref=c->mode==2?position(c->pose,c->target):c->target;
  c->cmd.x+=clip(ref.x-c->cmd.x,.016f);
  c->cmd.y+=clip(ref.y-c->cmd.y,.016f);
  c->cmd.w+=clip(ref.w-c->cmd.w,.08f);
 }
 c->phase=(c->phase+1)%10;
 float set[4];inverse(c->cfg,c->cmd,set);
 for(int i=0;i<4;i++)out.motor[i]=drive(c->loop+i,set[i],c->cfg.free_rad[i],c->cfg.polarity[i]);
 out.stby=true;return out;
}
