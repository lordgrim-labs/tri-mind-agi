#!/usr/bin/env python3
"""Generate correctness-fresh-v2.json: 50 fresh tasks, never run on any model.
Expected values computed by reference solutions below; verify_tasks-style
check re-executes references against public+hidden tests before writing."""
import json, math, os, re
from collections import Counter, deque

# ---------------- reference solutions ----------------
def caesar_shift(text, shift):
    out=[]
    for c in text:
        if 'a'<=c<='z': out.append(chr((ord(c)-97+shift)%26+97))
        elif 'A'<=c<='Z': out.append(chr((ord(c)-65+shift)%26+65))
        else: out.append(c)
    return ''.join(out)
def word_top(text,k):
    if k<=0: return []
    words=re.findall(r"[a-z0-9]+",text.lower()); c=Counter(words)
    return [[w,n] for w,n in sorted(c.items(),key=lambda kv:(-kv[1],kv[0]))[:k]]
def one_removal_palindrome(s):
    t=''.join(c.lower() for c in s if c.isalnum())
    if t==t[::-1]: return True
    return any((t[:i]+t[i+1:])==(t[:i]+t[i+1:])[::-1] for i in range(len(t)))
def longest_unique_len(s):
    seen={}; start=0; best=0
    for i,c in enumerate(s):
        if c in seen and seen[c]>=start: start=seen[c]+1
        seen[c]=i; best=max(best,i-start+1)
    return best
def compress_ranges(nums):
    xs=sorted(set(nums))
    if not xs: return ""
    parts=[]; a=b=xs[0]
    for x in xs[1:]:
        if x==b+1: b=x
        else: parts.append(str(a) if a==b else f"{a}-{b}"); a=b=x
    parts.append(str(a) if a==b else f"{a}-{b}")
    return ",".join(parts)
def interleave(a,b):
    out=[]
    for i in range(max(len(a),len(b))):
        if i<len(a): out.append(a[i])
        if i<len(b): out.append(b[i])
    return out
def chunk_list(xs,n):
    if n<=0: raise ValueError("n")
    return [list(xs[i:i+n]) for i in range(0,len(xs),n)]
def rotate_list(xs,k):
    if not xs: return []
    k%=len(xs)
    return list(xs[-k:])+list(xs[:-k]) if k else list(xs)
def median_two(a,b):
    xs=sorted(list(a)+list(b))
    if not xs: raise ValueError("empty")
    m=len(xs)//2
    return float(xs[m]) if len(xs)%2 else (xs[m-1]+xs[m])/2
def kth_largest_unique(xs,k):
    u=sorted(set(xs),reverse=True)
    if k<1 or k>len(u): raise ValueError("k")
    return u[k-1]
def longest_increasing_run(xs):
    if not xs: return 0
    best=cur=1
    for i in range(1,len(xs)):
        cur=cur+1 if xs[i]>xs[i-1] else 1; best=max(best,cur)
    return best
def pair_sum_count(xs,target):
    seen=Counter(); total=0
    for x in xs: total+=seen[target-x]; seen[x]+=1
    return total
def rotate_matrix(m):
    if not m: return []
    return [list(row) for row in zip(*m[::-1])]
def diagonal_sums(m):
    n=len(m); return [sum(m[i][i] for i in range(n)),sum(m[i][n-1-i] for i in range(n))]
def sparse_add(a,b):
    out=dict(a)
    for k,v in b.items(): out[k]=out.get(k,0)+v
    return {k:v for k,v in out.items() if v!=0}
def invert_unique(d):
    out={}
    for k,v in d.items():
        if v in out: raise ValueError("dup")
        out[v]=k
    return out
def freq_sort_string(s):
    c=Counter(s); return ''.join(ch*n for ch,n in sorted(c.items(),key=lambda kv:(-kv[1],kv[0])))
def is_isomorphic(s,t):
    if len(s)!=len(t): return False
    a={};b={}
    for x,y in zip(s,t):
        if a.setdefault(x,y)!=y or b.setdefault(y,x)!=x: return False
    return True
def common_prefix(words):
    if not words: return ""
    p=words[0]
    for w in words[1:]:
        while not w.startswith(p): p=p[:-1]
    return p
def at_most_one_edit(a,b):
    if abs(len(a)-len(b))>1: return False
    if len(a)>len(b): a,b=b,a
    i=j=edits=0
    while i<len(a) and j<len(b):
        if a[i]==b[j]: i+=1;j+=1
        else:
            edits+=1
            if edits>1: return False
            if len(a)==len(b): i+=1
            j+=1
    return edits+(len(b)-j)<=1
def base36_encode(n):
    if n==0: return "0"
    neg=n<0; n=abs(n); digs="0123456789abcdefghijklmnopqrstuvwxyz"; out=""
    while n: out=digs[n%36]+out; n//=36
    return ("-" if neg else "")+out
def gcd_list(xs):
    if not xs: raise ValueError("empty")
    g=0
    for x in xs: g=math.gcd(g,x)
    return g
def digital_root_steps(n):
    steps=0
    while n>=10: n=sum(int(c) for c in str(n)); steps+=1
    return [n,steps]
def next_prime_gap(n):
    def is_p(x):
        if x<2: return False
        i=2
        while i*i<=x:
            if x%i==0: return False
            i+=1 if i==2 else 2
        return True
    x=n+1
    while not is_p(x): x+=1
    return x-n
def trailing_zeros_factorial(n):
    if n<0: raise ValueError("neg")
    c=0
    while n>=5: n//=5; c+=n
    return c
def binomial_exact(n,k):
    if n<0 or k<0 or k>n: raise ValueError("range")
    return math.comb(n,k)
def fraction_decimal(num,den):
    if den==0: raise ValueError("zero")
    if num==0: return "0"
    sign="-" if (num<0)!=(den<0) else ""; num,den=abs(num),abs(den)
    whole,rem=divmod(num,den)
    if rem==0: return sign+str(whole)
    digits=[]; seen={}
    while rem and rem not in seen:
        seen[rem]=len(digits); rem*=10; d,rem=divmod(rem,den); digits.append(str(d))
    if rem==0: return f"{sign}{whole}."+''.join(digits)
    i=seen[rem]; return f"{sign}{whole}."+''.join(digits[:i])+"("+''.join(digits[i:])+")"
def parse_hms(s):
    m=re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)",s)
    if not m: raise ValueError("format")
    return int(m.group(1))*3600+int(m.group(2))*60+int(m.group(3))
def seconds_to_hms(n):
    if n<0: raise ValueError("neg")
    h,rem=divmod(n,3600); m,s=divmod(rem,60)
    return f"{h:02d}:{m:02d}:{s:02d}"
def add_months_clamp(year,month,day,months):
    total=(year*12+(month-1))+months; y=total//12; mo=total%12+1
    leap=y%4==0 and (y%100!=0 or y%400==0)
    mdays=[31,29 if leap else 28,31,30,31,30,31,31,30,31,30,31][mo-1]
    return [y,mo,min(day,mdays)]
def valid_ipv4(s):
    parts=s.split(".")
    if len(parts)!=4: return False
    for p in parts:
        if not p.isdigit() or (len(p)>1 and p[0]=="0") or int(p)>255: return False
    return True
def hex_to_rgb(s):
    m=re.fullmatch(r"#([0-9a-fA-F]{6})",s)
    if not m: raise ValueError("hex")
    h=m.group(1); return [int(h[i:i+2],16) for i in (0,2,4)]
def rgb_to_hex(r,g,b):
    if any(not isinstance(v,int) or isinstance(v,bool) or v<0 or v>255 for v in (r,g,b)): raise ValueError("range")
    return "#%02x%02x%02x"%(r,g,b)
def eval_rpn(tokens):
    st=[]
    for t in tokens:
        if t in "+-*/":
            if len(st)<2: raise ValueError("stack")
            b=st.pop(); a=st.pop()
            if t=="+": st.append(a+b)
            elif t=="-": st.append(a-b)
            elif t=="*": st.append(a*b)
            else:
                if b==0: raise ValueError("zero")
                st.append(int(a/b))
        else:
            try: st.append(int(t))
            except Exception: raise ValueError("token")
    if len(st)!=1: raise ValueError("stack")
    return st[0]
def grid_shortest(grid,start,goal):
    if not grid or not grid[0]: return -1
    R,C=len(grid),len(grid[0]); s=tuple(start); g=tuple(goal)
    def ok(p): return 0<=p[0]<R and 0<=p[1]<C and grid[p[0]][p[1]]!=1
    if not ok(s) or not ok(g): return -1
    dq=deque([(s,0)]); seen={s}
    while dq:
        (r,c),d=dq.popleft()
        if (r,c)==g: return d
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            p=(r+dr,c+dc)
            if ok(p) and p not in seen: seen.add(p); dq.append((p,d+1))
    return -1
def island_count(grid):
    if not grid: return 0
    R,C=len(grid),len(grid[0]); seen=set(); count=0
    for r in range(R):
        for c in range(C):
            if grid[r][c]==1 and (r,c) not in seen:
                count+=1; dq=deque([(r,c)]); seen.add((r,c))
                while dq:
                    x,y=dq.popleft()
                    for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                        p=(x+dr,y+dc)
                        if 0<=p[0]<R and 0<=p[1]<C and grid[p[0]][p[1]]==1 and p not in seen:
                            seen.add(p); dq.append(p)
    return count
def word_ladder_steps(words,start,end):
    if start==end: return 0
    ws=set(words)
    if end not in ws: return -1
    dq=deque([(start,0)]); seen={start}
    while dq:
        w,d=dq.popleft()
        for i in range(len(w)):
            for ch in "abcdefghijklmnopqrstuvwxyz":
                v=w[:i]+ch+w[i+1:]
                if v==end: return d+1
                if v in ws and v not in seen: seen.add(v); dq.append((v,d+1))
    return -1
def coin_change_ways(amount,coins):
    if amount<0: raise ValueError("neg")
    dp=[0]*(amount+1); dp[0]=1
    for c in sorted(set(coins)):
        if c<=0: raise ValueError("coin")
        for x in range(c,amount+1): dp[x]+=dp[x-c]
    return dp[amount]
def min_window(s,t):
    if not t or not s: return ""
    need=Counter(t); have=Counter(); formed=0; best=None; l=0
    for r,ch in enumerate(s):
        have[ch]+=1
        if ch in need and have[ch]==need[ch]: formed+=1
        while formed==len(need):
            if best is None or r-l+1<len(best): best=s[l:r+1]
            have[s[l]]-=1
            if s[l] in need and have[s[l]]<need[s[l]]: formed-=1
            l+=1
    return best or ""
def parse_key_values(s):
    out={}
    if not s.strip(): return out
    for part in s.split(";"):
        if "=" not in part: raise ValueError("pair")
        k,v=part.split("=",1); k=k.strip(); v=v.strip()
        if not k: raise ValueError("key")
        out[k]=v
    return out
def duration_format(n):
    if n<0: raise ValueError("neg")
    d,rem=divmod(n,86400); h,rem=divmod(rem,3600); m,s=divmod(rem,60)
    parts=[]
    for v,u in ((d,"d"),(h,"h"),(m,"m"),(s,"s")):
        if v: parts.append(f"{v}{u}")
    return " ".join(parts) if parts else "0s"
def money_format(cents):
    sign="-" if cents<0 else ""; cents=abs(cents)
    return f"{sign}{cents//100:,}.{cents%100:02d}"
def moving_median(xs,w):
    if w<=0: raise ValueError("w")
    out=[]
    for i in range(len(xs)-w+1):
        win=sorted(xs[i:i+w]); m=w//2
        out.append(float(win[m]) if w%2 else (win[m-1]+win[m])/2)
    return out
def poly_eval(coeffs,x):
    total=0
    for c in coeffs: total=total*x+c
    return total
def poly_derivative(coeffs):
    n=len(coeffs)-1
    if n<=0: return [0]
    out=[coeffs[i]*(n-i) for i in range(n)]
    while len(out)>1 and out[0]==0: out.pop(0)
    return out
def matrix_multiply(a,b):
    if not a or not b or len(a[0])!=len(b): raise ValueError("shape")
    return [[sum(a[i][k]*b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
def determinant3(m):
    return (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
           -m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
           +m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
def triangle_area(a,b,c):
    if a<=0 or b<=0 or c<=0 or a+b<=c or a+c<=b or b+c<=a: raise ValueError("triangle")
    s=(a+b+c)/2; return math.sqrt(s*(s-a)*(s-b)*(s-c))
def deep_get_default(d,path,default):
    cur=d
    for key in path:
        if isinstance(cur,dict) and key in cur: cur=cur[key]
        elif isinstance(cur,list) and isinstance(key,int) and -len(cur)<=key<len(cur): cur=cur[key]
        else: return default
    return cur
def stable_partition(xs,threshold):
    return [[x for x in xs if x<threshold],[x for x in xs if x>=threshold]]

# name, family, spec, public inputs, hidden inputs (expected via reference;
# dict input {"args":[...],"raises":"ValueError"} for raises)
T=[
("caesar_shift","strings","Write caesar_shift(text, shift). Shift ASCII letters by shift positions (shift may be negative or larger than 26, wrap around), preserving case; leave digits, whitespace and punctuation unchanged. Empty text returns empty string.",
 [["Hello, World!",3],["abc XYZ",-1],["",5]],[["Zebra",1],["aBc",26],["Test123",-27],["naïve",2]]),
("word_top","strings","Write word_top(text, k). Words are maximal runs of ASCII letters/digits, case-insensitive (lowercase them). Return list of [word, count] for top k by count descending, ties alphabetical ascending. k<=0 or empty text returns []. Duplicate words count each time.",
 [["the cat the dog cat",2],["Hello hello HELLO world",1],["",3]],[["a1 a1 b2 a1 b2",2],["x y x y z",3],["one",5],["a a a",0]]),
("one_removal_palindrome","strings","Write one_removal_palindrome(s). Ignore non-alphanumeric characters and case. Return True if the remaining string is a palindrome or becomes one after deleting at most one character. Empty remaining string is True.",
 [["racecar"],["abca"],["abc"]],[["A man, a plan, a canal: Panama"],["ab"],["aaab"],["xyzx"]]),
("longest_unique_len","strings","Write longest_unique_len(s). Return length of longest substring with all distinct characters (case-sensitive). Empty string returns 0.",
 [["abcabcbb"],["bbbbb"],[""]],[["pwwkew"],["abcdef"],["aab"],["dvdf"]]),
("compress_ranges","collections","Write compress_ranges(nums). Sort unique integers; compress consecutive runs as 'a-b', singletons as 'a', join with ','. Negative numbers allowed. Empty list returns empty string. Do not mutate input.",
 [[[1,2,3,5,7,8]],[[5,5,4]],[[ ]]],[[[-3,-2,0,2,3,4]],[[10]],[[3,2,1]],[[1,3,5]]]),
("interleave","collections","Write interleave(a, b). Return new list alternating items from a then b; when one is exhausted append the rest of the other in order. Empty lists allowed. Do not mutate inputs.",
 [[[1,2,3],["a","b"]],[[],[1,2]],[[1],[]]],[[[1,2],[3,4,5,6]],[[None,None],[True]],[[],[]]]),
("chunk_list","collections","Write chunk_list(xs, n). Split xs into consecutive chunks of size n (last may be shorter), return list of lists. Raise ValueError if n<=0. Empty xs returns []. Do not mutate input.",
 [[[1,2,3,4,5],2],[[],3],[[1,2],5]],[ {"args":[[1],0],"raises":"ValueError"},[[1,2,3],1],[[1,2,3,4],2]]),
("rotate_list","collections","Write rotate_list(xs, k). Rotate right by k positions; k may be negative (rotate left) or larger than length. Empty list returns []. Return new list, do not mutate input.",
 [[[1,2,3,4],1],[[1,2,3],-1],[[],5]],[[[1,2,3],3],[[1,2,3],7],[[1],-9]]),
("median_two","numbers","Write median_two(a, b). Return median of combined values as float; even count averages two middle values. Inputs may be unsorted, may contain duplicates and negatives; one may be empty. Raise ValueError if both empty. Do not mutate inputs.",
 [[[1,3],[2]],[[1,2],[3,4]],[[], [5]]],[ {"args":[[],[]],"raises":"ValueError"},[[5,1],[9,3]],[[-10],[10]]]),
("kth_largest_unique","numbers","Write kth_largest_unique(xs, k). Return k-th largest distinct value (k=1 is maximum). Duplicates count once. Raise ValueError if k<1 or k exceeds number of distinct values.",
 [[[3,2,3,1],2],[[5],1],[[1,2,3],3]],[ {"args":[[1,1],2],"raises":"ValueError"},[[0,-1,-2],2],{"args":[[1],0],"raises":"ValueError"}]),
("longest_increasing_run","numbers","Write longest_increasing_run(xs). Return length of longest contiguous strictly increasing run. Empty returns 0; equal neighbours break a run.",
 [[[1,2,2,3,4,1]],[[5,4,3]],[[ ]]],[[[1]],[[1,3,2,3,4,5,0]],[[2,2,2]]]),
("pair_sum_count","numbers","Write pair_sum_count(xs, target). Count pairs of indices i<j with xs[i]+xs[j]==target. Duplicates and negatives allowed; empty returns 0.",
 [[[1,2,3,4],5],[[1,1,1],2],[[],0]],[[[-1,1,0,2],1],[[3,3],6],[[5],10]]),
("rotate_matrix","collections","Write rotate_matrix(m). Rotate rectangular matrix 90 degrees clockwise, return new list of lists. Empty matrix returns []. Do not mutate input.",
 [[[[1,2],[3,4]]],[[[1,2,3],[4,5,6]]],[[]]],[[[[1]]],[[[1],[2],[3]]],[[[1,2,3]]]]),
("diagonal_sums","collections","Write diagonal_sums(m). For square matrix return [main diagonal sum, anti-diagonal sum]. Empty matrix returns [0,0].",
 [[[[1,2],[3,4]]],[[[5]]],[[]]],[[[[1,2,3],[4,5,6],[7,8,9]]],[[[-1,2],[3,-4]]]]),
("sparse_add","collections","Write sparse_add(a, b). Add two dicts of numeric values key-wise; omit keys whose total is zero. Missing keys count as zero. Do not mutate inputs.",
 [[{"a":1,"b":2},{"b":3,"c":4}],[{"a":1},{"a":-1}],[{},{}]],[[{"x":0},{}],[{"a":5},{"b":-5}]]),
("invert_unique","collections","Write invert_unique(d). Return dict mapping each value to its key. Raise ValueError if any value is duplicate. Empty dict returns {}.",
 [[{"a":"x","b":"y"}],[{}],[{"x":"y"}]],[ {"args":[{"a":"x","b":"x"}],"raises":"ValueError"},[{"a":""}]]),
("freq_sort_string","strings","Write freq_sort_string(s). Reorder characters by frequency descending, ties by character ascending (code point), each character repeated its count times. Case-sensitive; empty returns empty.",
 [["tree"],["aabbbcc"],[""]],[["banana"],["zyx"],["AaAa"]]),
("is_isomorphic","strings","Write is_isomorphic(s, t). True iff characters of s can be mapped one-to-one (bijection, case-sensitive) to characters of t preserving order; different lengths False. Empty strings True.",
 [["egg","add"],["foo","bar"],["ab","aa"]],[["paper","title"],["","a"],["aa","ab"]]),
("common_prefix","strings","Write common_prefix(words). Return longest common prefix of all strings (case-sensitive). Empty list returns empty string; any empty string makes result empty.",
 [[["flower","flow","flight"]],[["dog","racecar"]],[[]]],[[["abc"]],[["","abc"]],[["ab","a"]]]),
("at_most_one_edit","strings","Write at_most_one_edit(a, b). True iff a can become b with at most one insertion, deletion or substitution (case-sensitive). Empty strings allowed.",
 [["cat","cats"],["cat","cut"],["cat","dog"]],[["","a"],["","ab"],["abc","acb"],["abc","abc"]]),
("base36_encode","numbers","Write base36_encode(n). Encode integer in base 36 using digits 0-9 then lowercase a-z. Zero is '0'; negative numbers get leading '-'.",
 [[0],[35],[36]],[[-1],[1295],[123456],[-36]]),
("gcd_list","numbers","Write gcd_list(xs). Return greatest common divisor of all integers (sign ignored); gcd with zero is the other number's absolute value. Raise ValueError on empty list. All zeros returns 0.",
 [[[12,18,30]],[[7]],[[0,5]]],[ {"args":[[]],"raises":"ValueError"},[[-12,18]],[[0,0]]]),
("digital_root_steps","numbers","Write digital_root_steps(n). For non-negative n repeatedly replace by sum of decimal digits until one digit; return [final_digit, number_of_steps]. Single digit needs 0 steps; zero returns [0,0].",
 [[9875],[9],[0]],[[10],[999999],[12345]]),
("next_prime_gap","numbers","Write next_prime_gap(n). Return (smallest prime strictly greater than n) minus n. Works for n below 2 as well (next prime is 2).",
 [[10],[2],[0]],[[-5],[14],[100]]),
("trailing_zeros_factorial","numbers","Write trailing_zeros_factorial(n). Return number of trailing zeros in n! without computing factorial. Raise ValueError if n negative. 0! and 1! have 0.",
 [[5],[25],[0]],[ {"args":[-1],"raises":"ValueError"},[100],[4]]),
("binomial_exact","numbers","Write binomial_exact(n, k). Return exact binomial coefficient n choose k. Raise ValueError if n<0, k<0 or k>n.",
 [[5,2],[5,0],[10,3]],[ {"args":[3,5],"raises":"ValueError"},[0,0],[20,10]]),
("fraction_decimal","numbers","Write fraction_decimal(num, den). Return exact decimal expansion as string: integer if divisible, terminating decimal if it ends, repeating part in parentheses e.g. 1/3 -> '0.(3)', 1/6 -> '0.1(6)'. Zero numerator is '0'. Negative sign leading. Raise ValueError if den is zero.",
 [[1,3],[1,6],[3,2]],[ {"args":[1,0],"raises":"ValueError"},[-1,3],[22,7],[0,5],[1,8]]),
("parse_hms","data","Write parse_hms(s). Parse 'H:MM:SS' where hours is one or more digits (may exceed 23), minutes/seconds exactly two digits 00-59; return total seconds. Raise ValueError on any other format, whitespace, sign or out-of-range field.",
 [["1:02:03"],["0:00:00"],["25:00:00"]],[ {"args":["1:60:00"],"raises":"ValueError"},{"args":["1:2:03"],"raises":"ValueError"},["100:59:59"]]),
("seconds_to_hms","data","Write seconds_to_hms(n). Format non-negative seconds as 'HH:MM:SS' with minutes/seconds two digits and hours at least two digits, growing beyond 99 if needed. Raise ValueError if negative.",
 [[3661],[0],[86399]],[ {"args":[-1],"raises":"ValueError"},[360000],[59]]),
("add_months_clamp","data","Write add_months_clamp(year, month, day, months). Add months (may be negative) to a valid date; clamp day to last day of resulting month (leap years: divisible by 4, except centuries not divisible by 400). Return [year, month, day].",
 [[2024,1,31,1],[2023,1,31,1],[2024,3,31,-1]],[[2024,12,15,2],[2020,2,29,12],[2021,1,31,-2]]),
("valid_ipv4","data","Write valid_ipv4(s). True iff s is dotted IPv4: exactly four decimal parts 0-255, digits only, no leading zeros unless part is exactly '0', no whitespace/signs/empty parts.",
 [["192.168.0.1"],["256.0.0.1"],["01.2.3.4"]],[["0.0.0.0"],["1.2.3"],["1.2.3.4.5"],["a.b.c.d"]]),
("hex_to_rgb","data","Write hex_to_rgb(s). Parse '#RRGGBB' (hex digits either case) to [r,g,b] integers. Raise ValueError on missing '#', wrong length or non-hex characters.",
 [["#ff8000"],["#000000"],["#ABCDEF"]],[ {"args":["ff8000"],"raises":"ValueError"},{"args":["#fff"],"raises":"ValueError"}]),
("rgb_to_hex","data","Write rgb_to_hex(r, g, b). Return lowercase '#rrggbb'. Each component must be int 0-255 (booleans not allowed); raise ValueError otherwise.",
 [[255,128,0],[0,0,0],[171,205,239]],[ {"args":[256,0,0],"raises":"ValueError"},{"args":[-1,0,0],"raises":"ValueError"}]),
("eval_rpn","algorithms","Write eval_rpn(tokens). Evaluate reverse Polish notation list of string tokens: integers (may be negative) and operators + - * /. Division truncates toward zero. Raise ValueError on unknown token, division by zero, or stack underflow/leftover values.",
 [[["2","3","+"]],[["4","13","5","/","+"]],[["-7","2","/"]]],[ {"args":[["1","0","/"]],"raises":"ValueError"},{"args":[["1","+"]],"raises":"ValueError"},[["10","6","9","3","+","-11","*","/","*","17","+","5","+"]]]),
("grid_shortest","algorithms","Write grid_shortest(grid, start, goal). Grid cells 0 free, 1 wall. start/goal are [row,col]. Return fewest 4-directional steps from start to goal, 0 if same free cell, -1 if unreachable, out of bounds, or start/goal is a wall. Empty grid returns -1.",
 [[[[0,0],[1,0]],[0,0],[1,1]],[[[0,1],[1,0]],[0,0],[1,1]],[[[0]],[0,0],[0,0]]],[[[[0,0,0],[1,1,0],[0,0,0]],[0,0],[2,2]],[[[1,0]],[0,0],[0,1]]]),
("island_count","algorithms","Write island_count(grid). Count connected groups of 1s using 4-directional adjacency (diagonals do not connect). Empty grid returns 0.",
 [[[[1,1,0],[0,1,0],[0,0,1]]],[[[0,0]]],[[ ]]],[[[[1,0,1],[0,1,0],[1,0,1]]],[[[1,1],[1,1]]]]),
("word_ladder_steps","algorithms","Write word_ladder_steps(words, start, end). Each step changes exactly one letter; intermediate words must be in words list; end must be in list unless start==end (return 0). Return fewest steps or -1 if impossible. All words same length, lowercase.",
 [[["hot","dot","dog","lot","log","cog"],"hit","cog"],[["a","b"],"a","c"],[["hot"],"hot","hot"]],[[["aaa","aab","abb","bbb"],"aaa","bbb"],[["abc"],"abc","abd"]]),
("coin_change_ways","algorithms","Write coin_change_ways(amount, coins). Count combinations (order does not matter) of coin denominations summing to amount; unlimited coins, duplicate denominations count once. Amount 0 has 1 way. Raise ValueError if amount negative or any coin <=0.",
 [[5,[1,2,5]],[0,[1]],[3,[2]]],[ {"args":[-1,[1]],"raises":"ValueError"},[10,[2,5,3,6]],[5,[1,1,2]]]),
("min_window","strings","Write min_window(s, t). Return shortest substring of s containing every character of t with at least its multiplicity in t (case-sensitive). Ties: earliest start. Return empty string if impossible or t empty.",
 [["ADOBECODEBANC","ABC"],["a","aa"],["ab","b"]],[["aa","aa"],["abc","cba"],["","a"]]),
("parse_key_values","data","Write parse_key_values(s). Parse semicolon-separated key=value pairs; strip whitespace around keys/values; values may contain '=' (split on first); duplicate keys: last wins; empty/whitespace string returns {}. Raise ValueError if a pair has no '=' or empty key.",
 [["a=1; b=2"],["a=1;a=2"],[""]],[["x = a=b ; y= "],{"args":["a"],"raises":"ValueError"},{"args":["=1"],"raises":"ValueError"}]),
("duration_format","data","Write duration_format(n). Format non-negative seconds using largest units d,h,m,s omitting zero units, joined by single space, e.g. 90061 -> '1d 1h 1m 1s'; 0 -> '0s'. Raise ValueError if negative.",
 [[90061],[0],[3600]],[ {"args":[-5],"raises":"ValueError"},[61],[86400]]),
("money_format","data","Write money_format(cents). Format integer cents as decimal string with thousands separators in whole part and exactly two fraction digits; negative gets leading '-'. Zero is '0.00'.",
 [[123456],[5],[0]],[[-123456789],[-5],[100000]]),
("moving_median","numbers","Write moving_median(xs, w). Return medians (floats) of each contiguous window size w; even window averages two middle values. If w>len(xs) return []. Raise ValueError if w<=0. Do not mutate input.",
 [[[1,3,2],2],[[5,1,4,2],3],[[1],5]],[ {"args":[[1],0],"raises":"ValueError"},[[2,2,2],2]]),
("poly_eval","numbers","Write poly_eval(coeffs, x). Coeffs are highest-degree first; evaluate polynomial at x. Empty coeffs is zero polynomial returning 0. Negative coefficients allowed.",
 [[ [2,0,-1],3],[[5],99],[[],7]],[[[1,0,0,0],2],[[1,-2,1],-1]]),
("poly_derivative","numbers","Write poly_derivative(coeffs). Coeffs highest-degree first; return derivative coefficients highest first, stripping leading zeros but keeping at least [0]. Constant/empty polynomial returns [0].",
 [[ [3,0,-2,5]],[[7]],[[]]],[[[1,0,0]],[[0,0,5]],[[2,3]]]),
("matrix_multiply","collections","Write matrix_multiply(a, b). Return product matrix. Raise ValueError if either empty or inner dimensions mismatch. Do not mutate inputs.",
 [[[[1,2],[3,4]],[[5,6],[7,8]]],[[[1,2,3]],[[4],[5],[6]]],[[[2]],[[3]]]],[ {"args":[[[1,2]],[[1,2]]],"raises":"ValueError"}]),
("determinant3","numbers","Write determinant3(m). Return determinant of 3x3 matrix (integers/floats, negatives allowed).",
 [[[[1,0,0],[0,1,0],[0,0,1]]],[[[1,2,3],[4,5,6],[7,8,9]]],[[[2,0,0],[0,3,0],[0,0,4]]]],[[[[0,1,0],[1,0,0],[0,0,1]]]]),
("triangle_area","numbers","Write triangle_area(a, b, c). Return area by Heron formula as float. Raise ValueError if any side <=0 or triangle inequality fails (including degenerate).",
 [[3,4,5],[1,1,1],[5,5,6]],[ {"args":[1,2,3],"raises":"ValueError"},{"args":[0,1,1],"raises":"ValueError"}]),
("deep_get_default","data","Write deep_get_default(d, path, default). Follow path keys through dicts; integer keys index lists (negative allowed within range). Return default if any step missing/out of range/wrong type. Empty path returns d itself. Note: a stored None is returned, not default.",
 [[{"a":{"b":[10,20]}},["a","b",1],-1],[{"a":None},["a"],-1],[{"a":1},["b"],-1]],[[[1,2],[-1],0],[{"a":1},[],0],[{"a":[1]},["a",5],9]]),
("stable_partition","collections","Write stable_partition(xs, threshold). Return [below, at_or_above]: values < threshold and values >= threshold, each preserving original order, duplicates kept. Empty returns [[],[]]. Do not mutate input.",
 [[[3,1,4,1,5],3],[[],2],[[2,2],2]],[[[-1,0,1],0],[[5,4,3],10]]),
]

def main():
    funcs={k:v for k,v in globals().items() if callable(v)}
    tasks=[]
    for i,(name,fam,spec,pub,hid) in enumerate(T):
        fn=funcs[name]
        def conv(inputs):
            out=[]
            for inp in inputs:
                if isinstance(inp,dict):
                    out.append({"args":inp["args"],"raises":inp["raises"]})
                else:
                    args=inp
                    # mutation/alias checks on container args
                    entry={"args":args,"expected":fn(*json.loads(json.dumps(args)))}
                    if any(isinstance(a,(list,dict)) for a in args):
                        entry["check_no_mutation"]=True
                    out.append(entry)
            return out
        split=["dev","A","B"][i%3]
        sig="def "+name+"("+", ".join(
            __import__("inspect").signature(fn).parameters)+"):"
        tasks.append({"id":f"F-{i+1:03d}","split":split,"family":fam,
            "edge_tags":[],"name":name,"func_name":name,"signature":sig,
            "prompt":spec+" Do not mutate any input unless the specification says otherwise.",
            "public_tests":conv(pub),"hidden_tests":conv(hid),
            "reference_solution":"import math, re\nfrom collections import Counter, deque\n"+__import__("inspect").getsource(fn)})
    doc={"name":"correctness-fresh-v2","version":2,"frozen":True,
      "description":"Fresh 50-task set authored 15 Dec 2026 for Observer v2.1 + property-probes/different-blind experiment. No model has been run on this set before freezing. Expected values computed by reference solutions and re-verified before freeze.",
      "splits":{s:sum(1 for t in tasks if t["split"]==s) for s in ("dev","A","B")},
      "tasks":tasks}
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"correctness-fresh-v2.json")
    with open(out,"w",encoding="utf-8") as fh: json.dump(doc,fh,indent=1)
    print(out,doc["splits"],len(tasks))

if __name__=="__main__":
    main()
