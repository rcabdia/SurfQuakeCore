c ==========================================================
c Return the "logical" length of a string (trimmed length),
c i.e., index of last non-blank character, or 0 if all blank.
c CPS often uses this as lgstr(string).
c ==========================================================
      integer function lgstr(str)
      character*(*) str
      integer i
      lgstr = 0
      do 10 i = len(str), 1, -1
         if (str(i:i) .ne. ' ') then
            lgstr = i
            return
         endif
10    continue
      return
      end
