/* For checks of the kit on simulated chips, with LD_PRELOAD before the simulated GPU: the kernel refuses everything after
 * FAIL_AFTER submissions of a program, so the device is lost. Only with the driver in the folder FAIL_IN, and if it is set, only in the program FAIL_PROGRAM.   cc -shared -fPIC -o fail-submit.so fail-submit.c -ldl */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#define SUBMIT (0x40 + 10)   /* DRM_COMMAND_BASE + DRM_ASAHI_SUBMIT */
int ioctl(int fd, unsigned long request, ...) {
   static int (*next)(int, unsigned long, ...); static int count;
   va_list l; va_start(l, request); void *arg = va_arg(l, void *); va_end(l);
   if (!next) next = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
   if (_IOC_TYPE(request) == 'd' && _IOC_NR(request) == SUBMIT) {
      const char *in = getenv("FAIL_IN"), *libs = getenv("LD_LIBRARY_PATH"); char want[64];
      snprintf(want, sizeof want, "/%s:", in ? in : "");
      const char *program = getenv("FAIL_PROGRAM");
      if (in && (!program || !strcmp(program, program_invocation_short_name)) && libs && strstr(libs, want) && __atomic_add_fetch(&count, 1, __ATOMIC_RELAXED) > atoi(getenv("FAIL_AFTER") ?: "0")) { errno = EIO; return -1; }
   }
   return next(fd, request, arg);
}
