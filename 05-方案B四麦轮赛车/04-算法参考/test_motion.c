/* Host test only. Compile this one file with -DBENCH, not part of target firmware. */
#ifdef BENCH
#include "motion.c"
#include <assert.h>
#include <stdio.h>
static Config testcfg(void){
 Config a={.r=.0325f,.k=.185f,.ky=.94f,.limit=16,.verified=true};
 for(int i=0;i<4;i++){a.cpr[i]=1800;a.free_rad[i]=26;a.enc[i]=1;a.polarity[i]=1;}
 return a;
}
static uint8_t data[21]={165,178,1,0,2,44,1,56,255,144,1,0,0,0,0,0,0,40,0,170,187};
static void update(uint16_t seq){put16(data+2,seq);put16(data+19,crc16(data,19));}
/* Optional host-only, line oriented simulation. Each request is one hex-encoded
   V2 command. Return a real F407 report followed by simulated ground truth.
   Duplicate frames, sequence echo and CRC are exercised across the language boundary. */
static int bridge(bool push){
 Config cfg=testcfg();
 Car car;uint16_t counts[4]={0};
 Vec actual=push?(Vec){.600f,-.025f,0}:(Vec){1.0f,.5f,0};
 float wheel[4]={0},fraction[4]={0};
 if(!arm(&car,cfg,push?actual:(Vec){1.020f,.485f,.030f},counts,0))return 1;
 unsigned now=0;
 for(;;){
  uint8_t telemetry[17],request[21];
  report(&car,telemetry);
  for(int i=0;i<17;i++)printf("%02x",telemetry[i]);
  printf(" %.6f %.6f %.8f\n",actual.x*1000,actual.y*1000,actual.w);
  fflush(stdout);
  char line[64];
  if(!fgets(line,sizeof line,stdin))return 0;
  if(strcspn(line,"\r\n")!=42)return 2;
  for(int i=0;i<21;i++){
   unsigned byte;
   if(sscanf(line+2*i,"%2x",&byte)!=1)return 3;
   request[i]=(uint8_t)byte;
  }
  if(!receive(&car,request,21,now))return 4;
  Vec after=car.pose;
  if(receive(&car,request,21,now)||after.x!=car.pose.x||after.y!=car.pose.y||after.w!=car.pose.w)return 5;
  for(int j=0;j<10;j++){
   Vec vel=forward(cfg,wheel);
   /* Fixed artificial slip and gyro bias. No real vehicle measurements. */
   float vx=.92f*vel.x, vy=.78f*vel.y, mid=actual.w+vel.w*DT*.5f;
   actual.x+=DT*(vx*cosf(mid)-vy*sinf(mid));
   actual.y+=DT*(vx*sinf(mid)+vy*cosf(mid));
   actual.w=wrap(actual.w+vel.w*DT);
   for(int i=0;i<4;i++){
    fraction[i]+=wheel[i]*DT*cfg.cpr[i]/TAU;
    int n=(int)roundf(fraction[i]);fraction[i]-=n;counts[i]=(uint16_t)(counts[i]+n);
   }
   now+=2;
   Outputs out=step(&car,counts,vel.w+.003f,now,true);
   if(!out.stby)return 6;
   for(int i=0;i<4;i++){
    Pins p=out.motor[i];
    wheel[i]+=.08f*((p.in1-p.in2)*p.pwm*cfg.free_rad[i]-wheel[i]);
   }
  }
 }
}
int main(int argc,char **argv){
 if(argc==2&&strcmp(argv[1],"--bridge")==0)return bridge(false);
 if(argc==2&&strcmp(argv[1],"--push-bridge")==0)return bridge(true);
 Config cfg=testcfg();Car car;uint16_t q[4]={65532,1,0,0};
 assert(!arm(&car,(Config){0},(Vec){0},q,0));
 assert(arm(&car,cfg,(Vec){0},q,0));
 assert(receive(&car,data,21,0));
 assert(!receive(&car,data,21,1));
 assert(fabsf(car.target.y+.2f)<.001f);
 assert(crc16((const uint8_t*)"123456789",9)==0x29b1);
 for(int i=-5;i<=5;i++)for(int j=-5;j<=5;j++)for(int k=-3;k<=3;k++){
  Vec v={i*.1f,j*.1f,k*.5f};float t[4];float s=inverse(cfg,v,t);Vec z=forward(cfg,t);
  assert(fabsf(z.x*s-v.x)<1e-5f&&fabsf(z.y*s-v.y)<1e-5f&&fabsf(z.w*s-v.w)<1e-5f);
  for(int l=0;l<4;l++)assert(fabsf(t[l])<=cfg.limit+.0001f);
 }
 PI loop={0};assert(drive(&loop,4,26,1).in1==1);loop.rpm_rad=2;
 for(int i=0;i<10;i++)assert(!drive(&loop,-4,26,1).in2);
 loop.rpm_rad=0;
 for(int i=0;i<3;i++)assert(!drive(&loop,-4,26,1).in2);
 assert(drive(&loop,-4,26,1).in2);
 float wheel[4]={0},frac[4]={0};
 unsigned seq=1;
 for(int ms=2;ms<=6000;ms+=2){
  if(ms%20==0){update(++seq);assert(receive(&car,data,21,ms));}
  Outputs o=step(&car,q,forward(cfg,wheel).w,ms,true);assert(o.stby);
  for(int i=0;i<4;i++){
   Pins p=o.motor[i];assert(!(p.in1&&p.in2));
   wheel[i]+=.08f*((p.in1-p.in2)*p.pwm*cfg.free_rad[i]-wheel[i]);
   frac[i]+=wheel[i]*DT*cfg.cpr[i]/TAU;
   int n=(int)roundf(frac[i]);frac[i]-=n;q[i]=(uint16_t)(q[i]+n);
  }
 }
 printf("Sim goal (300,-200,400); result mm mm mrad: %.2f %.2f %.2f\n",car.pose.x*1000,car.pose.y*1000,car.pose.w*1000);
 assert(hypotf(car.pose.x-.3f,car.pose.y+.2f)<.02f&&fabsf(car.pose.w-.4f)<.04f);
 uint8_t out[17];report(&car,out);
 for(int i=0;i<17;i++){printf("%02x",out[i]);}puts("");
 for(int ms=6002;ms<=6112;ms+=2)step(&car,q,0,ms,true);
 assert(!car.armed);update(++seq);assert(!receive(&car,data,21,6114));
 assert(arm(&car,cfg,(Vec){0},q,0));data[17]=0;update(65535);assert(receive(&car,data,21,0));
 update(0);assert(receive(&car,data,21,0));
 for(int ms=2;ms<120;ms+=2)assert(step(&car,q,0,ms,true).stby);
 assert(!step(&car,q,0,120,true).stby);
 assert(arm(&car,cfg,(Vec){0},q,0));data[4]=130;data[11]=100;update(1);assert(receive(&car,data,21,0));
 assert(fabsf(car.pose.x-.03f)<1e-6f);update(2);data[5]^=1;assert(!receive(&car,data,21,1));
 assert(!step(&car,q,0,2,false).stby&&!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));data[11]=125;update(3);assert(!receive(&car,data,21,0)&&!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));assert(!step(&car,q,0,4,true).stby&&!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));assert(!step(&car,q,NAN,2,true).stby&&!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));q[0]+=240;assert(!step(&car,q,0,2,true).stby&&!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));
 for(int ms=2;ms<=120;ms+=2)assert(!step(&car,q,0,ms,true).stby);
 assert(!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));data[4]=1;data[11]=0;data[17]=151;
 update(4);assert(!receive(&car,data,21,0)&&!car.armed);
 assert(arm(&car,cfg,(Vec){0},q,0));data[4]=0;data[17]=0;
 update(5);assert(!receive(&car,data,21,0)&&!car.armed);
 puts("847 twists, TB6612 reversal, framed serial, correction, timeout and safety: OK");
 return 0;
}
#endif
