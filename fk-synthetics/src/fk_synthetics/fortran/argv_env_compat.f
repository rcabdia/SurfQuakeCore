c ==========================================================
c argv_env_compat.f  (FORTRAN 77, fixed-form)
c
c Provide mnmarg/mgtarg based on environment variable CPS_ARGV.
c Tokens are separated by spaces. (No quote handling.)
c
c Example:
c   CPS_ARGV="hprep96p -M /path/model -d /path/distances.txt -HS 1 -HR 0"
c
c ==========================================================

      integer function mnmarg()
      character*4096 s
      integer n, i, istat

      call getenv('CPS_ARGV', s)
      n = 4096
10    continue
      if (n .le. 0) goto 20
      if (s(n:n) .ne. ' ') goto 20
      n = n - 1
      goto 10
20    continue
      if (n .le. 0) then
         mnmarg = 0
         return
      endif

      mnmarg = 0
      istat = 0
      do 30 i = 1, n
         if (s(i:i) .ne. ' ' .and. istat .eq. 0) then
            mnmarg = mnmarg + 1
            istat = 1
         endif
         if (s(i:i) .eq. ' ') istat = 0
30    continue

      return
      end


      subroutine mgtarg(iarg, arg)
      integer iarg
      character*(*) arg
      character*4096 s
      integer n, i, tok, istat, i1, i2, maxo, k
      character*1 c

      arg = ' '
      call getenv('CPS_ARGV', s)

      n = 4096
40    continue
      if (n .le. 0) goto 50
      if (s(n:n) .ne. ' ') goto 50
      n = n - 1
      goto 40
50    continue
      if (n .le. 0) return

      tok = 0
      istat = 0
      i1 = 1
      i2 = 0

      do 100 i = 1, n+1
         if (i .le. n) then
            c = s(i:i)
         else
            c = ' '
         endif

         if (c .ne. ' ' .and. istat .eq. 0) then
            tok = tok + 1
            i1 = i
            istat = 1
         endif

         if (c .eq. ' ' .and. istat .eq. 1) then
            i2 = i - 1
            if (tok .eq. iarg) then
               maxo = len(arg)
               k = 0
               do 200 j = i1, i2
                  k = k + 1
                  if (k .gt. maxo) return
                  arg(k:k) = s(j:j)
200            continue
               return
            endif
            istat = 0
         endif
100   continue

      return
      end

c ==========================================================
c Provide iargc/getarg using CPS_ARGV.
c Needed for programs (e.g. hpulse96) that use getarg/iargc.
c ==========================================================

      integer function iargc()
      integer narg
      narg = mnmarg()
c mnmarg counts tokens including argv0, so iargc is tokens-1
      if (narg .le. 0) then
         iargc = 0
      else
         iargc = narg - 1
      endif
      return
      end


      subroutine getarg(iarg, arg)
      integer iarg
      character*(*) arg
c Fortran getarg(0)=argv0, so map to mgtarg(1)
      call mgtarg(iarg + 1, arg)
      return
      end

c ==========================================================
c myfunc: replacement for GETARG used inside hpulse96_mod.f
c Reads tokens from CPS_ARGV through existing mgtarg().
c
c hpulse builds a command string by calling getarg(i,name)
c with i from 1..nmarg. In native execution, getarg(1) is
c the first argument after program name.
c
c Our mgtarg() is 1-based and includes argv0 at index 1.
c So argument i corresponds to token (i+1).
c ==========================================================

      subroutine myfunc(iarg, arg)
      integer iarg
      character*(*) arg
      call mgtarg(iarg + 1, arg)
      return
      end