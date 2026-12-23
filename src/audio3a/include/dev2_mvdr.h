/* Audio3A dev2 f23a6f3, RK3588 v14 linear array, channel slots 1,0,3,2,5,4,7,6. */
#ifndef DEV2_MVDR_H
#define DEV2_MVDR_H
#include <stdint.h>

typedef struct LinearDasBeamformer LinearDasBeamformer;
LinearDasBeamformer *Dev2MVDR_Create(void);
void Dev2MVDR_Destroy(LinearDasBeamformer *das);
void Dev2MVDR_Process(LinearDasBeamformer *das, const int16_t *const channels[8], int16_t mono[256]);

#endif
