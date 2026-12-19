"""Deterministic checks for scheduling and extra verification accounting."""
from math import isclose
import pipeline_decode as pp


def main():
    stages={1:40.,2:53.,3:55.,4:56.}
    assert pp.makespan([2,2], stages, stages)==159.
    assert pp.makespan([4], stages, stages)==112.
    assert pp.makespan([2,2], stages, stages, {2:4.})==163.
    assert pp.makespan([2,2], stages, stages, {2:60.})==226.
    assert pp.throughput(100,100,5,1)==25 and pp.throughput(100,100,5,2)==50
    assert pp.throughput(80,120,6,5)==50 and pp.throughput(80,120,6,1,20,20)==25
    assert len(list(pp.schedules(16,2)))==15
    assert sum(1 for n in range(1,17) for _ in pp.schedules(16,n))==32768
    for k in (1,3,7,11):
        front = {i:k*i+5. for i in range(1,10)}
        back = {i:80/(i+3)+10. for i in range(1,10)}
        best = pp.best_split(9,{12:(front,back)})[0]
        all_times = [pp.makespan(order,front,back) for g in range(2,10) for order in pp.schedules(9,g)]
        assert isclose(min(all_times), best["best_ms"])
        assert best["tested"]+best["ruled_out"]==len(all_times)
    assert pp.copy_suffix([1,2,8,11,1,2],limit=6)==([8,11,1,2,8,11],2)
    assert pp.copy_suffix([0,1,2,1,2,1],limit=3)==([2,1,2],3)
    assert pp.copy_suffix([1,2,1])==([],0)
    assert pp.extra_tokens([7,8],[7,6,5,4],2)==0
    assert pp.extra_tokens([7,6],[7,6,5,4],2)==1
    assert pp.extra_tokens([7,6,5],[7,6,5,4],2)==2
    assert pp.extra_tokens([7,6],[7,6],2)==0
    plan=[(-1,0,0,0,0.),(0,1,1,0,-1.),(1,2,2,0,-2.),(0,3,1,1,-2.5),
          (1,4,2,1,-3.),(4,5,3,0,-4.),(3,6,2,0,-5.),(0,7,1,2,-6.)]
    assert pp.overflow(plan,0,[1,4,5,6,7],4)[:2]==(2,2)
    assert pp.overflow(plan,0,[1,4,8,6],4)[:2]==(2,1)
    assert pp.overflow(plan,0,[1,4],4)[:2]==(2,0)
    assert pp.overflow(plan,0,[7,0,1],4)[:2]==(1,1)
    assert pp.overflow(plan,0,[1,2,8,5],4)[:2]==(3,0)
    assert pp.overflow(plan,0,[3,6,7],4)[:2]==(2,1)
    assert pp.overflow(plan,0,[1,4,5,7],4)[3]==2
    assert 1.36 < pp.overflow(plan,0,[1,4,6,7],4)[2] < 1.37
    print("Verified ordered waves, overlap bounds, prefix copy and conditional tree walks")


if __name__=="__main__":
    main()
