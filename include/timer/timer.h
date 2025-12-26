#ifndef Timer_H
#define Timer_H

#include <sys/time.h>

static inline double Get_time()
{
    struct timeval tp;
    struct timezone tzp;
    int i = gettimeofday(&tp, &tzp);
    return (((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6) * 1000);
}

#endif // Timer_H


