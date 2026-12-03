"""Synthetic CPU tests; portable temp roots; no model downloads or device services."""
import copy
import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("visual_joint_study_tests", HERE / "study.py")
study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(study)
obj, torch, np = study.obj, study.torch, study.np
ref = obj.reference
torch.set_num_threads(1)


def scalar_reference(p, y, mask):
    """Independent Python scalar formula, including its analytic gradient."""
    shape = p.shape
    cells = [(t,s,h) for t in range(shape[0]) for s in range(shape[1])
             for h in range(8) if bool(mask[t,s,h])]
    grad = torch.zeros_like(p)
    if not cells:
        return 0., grad
    huber = 0.
    times = sorted({t for t,s,h in cells})
    rank = 0.
    for t,s,h in cells:
        d = float(p[t,s,h]-y[t,s,h])
        huber += .5*d*d if abs(d) < 1 else abs(d)-.5
        grad[t,s,h] += (d if abs(d) < 1 else math.copysign(1,d))/len(cells)
    for t in times:
        row = [(s,h) for tt,s,h in cells if tt == t]
        best = max(float(y[t,s,h]) for s,h in row)
        winners = [(s,h) for s,h in row if float(y[t,s,h]) >= best-1e-6]
        top = max(float(p[t,s,h]) for s,h in row)
        weights = {a:math.exp(float(p[t,a[0],a[1]])-top) for a in row}
        total = sum(weights.values())
        for a in winners:
            rank -= math.log(weights[a]/total)/len(winners)/len(times)
        for s,h in row:
            grad[t,s,h] += .2/len(times)*(weights[s,h]/total -
                (1/len(winners) if (s,h) in winners else 0.))
    return huber/len(cells)+.2*rank, grad


def example(t=3, slots=2):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(t, slots, 10)).astype(np.float32)
    y = np.full((t, slots, 8), np.nan, np.float32)
    y[-1] = rng.normal(size=(slots, 8)).astype(np.float32)
    valid = np.zeros_like(y, dtype=bool); valid[-1] = True
    reset = np.zeros((t,slots), bool);reset[0] = True
    return dict(values=x, known=np.ones_like(x,dtype=bool), targets=y, valid=valid,
        resets=reset, scene_slot=0, context_values=np.zeros((t,12),np.float32),
        context_known=np.ones((t,12),bool))


def network(seed=9):
    torch.manual_seed(seed)
    return ref.BeliefValues(mode="observed")


class JointLossTests(unittest.TestCase):
    def test_matches_independent_scalar_value_and_gradient_with_mask_and_cross_slot_ties(self):
        p = torch.tensor([[[.4,-.1,1.,0.,0.,0.,0.,0.],
                           [.6,.2,0.,0.,0.,0.,0.,0.]],
                          [[-.2,.8,0.,0.,0.,0.,0.,0.],
                           [.1,.9,0.,0.,0.,0.,0.,0.]]],dtype=torch.float64,requires_grad=True)
        m = torch.zeros_like(p,dtype=torch.bool);m[:,:,:2]=True
        y = torch.full_like(p,float('nan'))
        y[0,0,:2]=torch.tensor([1.,0.]);y[0,1,:2]=torch.tensor([1.,-.3])
        y[1,0,:2]=torch.tensor([.2,.7]);y[1,1,:2]=torch.tensor([.7,.1])
        expected,gradient=scalar_reference(p.detach(),y,m)
        loss=obj.joint_value_loss(p,y,m);loss.backward()
        self.assertAlmostEqual(float(loss),expected,places=12)
        torch.testing.assert_close(p.grad,gradient,rtol=1e-12,atol=1e-12)

    def test_single_slot_is_original_loss_and_gradient_across_multiple_times(self):
        p=torch.linspace(-1,1,24,dtype=torch.float64).reshape(3,1,8).requires_grad_()
        y=torch.flip(p.detach(),dims=[2]);m=torch.ones_like(p,dtype=torch.bool);m[1,0,2:]=False
        a=obj.joint_value_loss(p,y,m);ga=torch.autograd.grad(a,p)[0]
        q=p.detach().clone().requires_grad_()
        b=obj.value_loss(q.reshape(-1,8),y.reshape(-1,8),m.reshape(-1,8))
        gb=torch.autograd.grad(b,q)[0]
        self.assertEqual(float(a),float(b));self.assertTrue(torch.equal(ga,gb))

    def test_different_times_never_share_softmax(self):
        p=torch.zeros((2,2,8),dtype=torch.float64,requires_grad=True)
        y=torch.zeros_like(p);y[0,0,0]=1;y[1,1,0]=1
        m=torch.zeros_like(p,dtype=torch.bool);m[:,:,0]=True
        a=obj.joint_value_loss(p,y,m);ga=torch.autograd.grad(a,p)[0]
        q=p.detach().clone();q[1,1,0]=8;q.requires_grad_()
        b=obj.joint_value_loss(q,y,m);gb=torch.autograd.grad(b,q)[0]
        self.assertTrue(torch.equal(ga[0],gb[0]))
        self.assertFalse(torch.equal(ga[1],gb[1]))

    def test_slot_offset_changes_joint_ranking_but_not_original_slot_ranking(self):
        p=torch.zeros((1,2,8),dtype=torch.float64);p[0,:,0]=1
        y=torch.zeros_like(p);y[0,0,0]=.2;y[0,1,0]=1
        m=torch.zeros_like(p,dtype=torch.bool);m[:,:,:2]=True
        q=p.clone();q[:,0,:]+=3
        def ranking(fn,z):
            return (fn(z,y,m)-fn(z,y,m,ranking_weight=0))/.2
        legacy=lambda z,y,m,**kw:obj.value_loss(z.reshape(-1,8),y.reshape(-1,8),m.reshape(-1,8),**kw)
        self.assertAlmostEqual(float(ranking(legacy,p)),float(ranking(legacy,q)),places=12)
        self.assertGreater(float(ranking(obj.joint_value_loss,q)),float(ranking(obj.joint_value_loss,p)))

    def test_invalid_nan_and_extreme_logits_are_not_candidates_and_have_zero_gradient(self):
        p=torch.full((2,2,8),float('nan'),dtype=torch.float64)
        y=p.clone();m=torch.zeros_like(p,dtype=torch.bool)
        p[1,0,0]=.2;y[1,0,0]=.5;m[1,0,0]=True
        p[1,1,7]=1e100;p.requires_grad_()
        loss=obj.joint_value_loss(p,y,m);loss.backward()
        self.assertAlmostEqual(float(loss),.045,places=12)
        self.assertTrue(torch.equal(p.grad[~m],torch.zeros_like(p.grad[~m])))
        self.assertAlmostEqual(float(p.grad[1,0,0]),-.3,places=12)

    def test_entirely_invalid_helper_is_finite_graph_zero(self):
        p=torch.full((3,2,8),float('nan'),requires_grad=True)
        m=torch.zeros_like(p,dtype=torch.bool)
        z=obj.joint_value_loss(p,p.detach(),m);z.backward()
        self.assertEqual(float(z),0.);self.assertTrue(torch.equal(p.grad,torch.zeros_like(p)))

    def test_all_tied_teacher_is_uniform_ce_not_zero_loss(self):
        p=torch.zeros((1,2,8),dtype=torch.float64,requires_grad=True)
        y=torch.zeros_like(p);m=torch.zeros_like(p,dtype=torch.bool);m[:,:,:2]=True
        loss=obj.joint_value_loss(p,y,m);loss.backward()
        self.assertAlmostEqual(float(loss),.2*math.log(4),places=12)
        torch.testing.assert_close(p.grad,torch.zeros_like(p),atol=1e-12,rtol=0)
        q=p.detach().clone();q[0,0,0]=2;q.requires_grad_()
        rank=(obj.joint_value_loss(q,y,m)-obj.joint_value_loss(q,y,m,ranking_weight=0))/.2
        self.assertGreater(float(rank),math.log(4))

    def test_cross_slot_tie_tolerance_and_slot_permutation(self):
        p=torch.linspace(-.7,.8,24,dtype=torch.float64).reshape(1,3,8).requires_grad_()
        y=torch.zeros_like(p);y[0,0,0]=1.;y[0,2,1]=1.-5e-7
        m=torch.ones_like(p,dtype=torch.bool)
        expected,g=scalar_reference(p.detach(),y,m)
        loss=obj.joint_value_loss(p,y,m);loss.backward()
        self.assertAlmostEqual(float(loss),expected,places=12)
        torch.testing.assert_close(p.grad,g,rtol=1e-12,atol=1e-12)
        order=[2,0,1];q=p.detach()[:,order,:].clone().requires_grad_()
        qloss=obj.joint_value_loss(q,y[:,order,:],m[:,order,:]);qloss.backward()
        self.assertAlmostEqual(float(qloss),float(loss),places=12)
        torch.testing.assert_close(q.grad,p.grad[:,order,:],atol=1e-12,rtol=1e-12)

    def test_valid_nonfinite_and_wrong_shape_are_rejected(self):
        p=torch.zeros((1,2,8));m=torch.ones_like(p,dtype=torch.bool);y=p.clone();y[0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'valid'):obj.joint_value_loss(p,y,m)
        with self.assertRaisesRegex(ValueError,'time'):obj.joint_value_loss(p.reshape(1,-1),p.reshape(1,-1),m.reshape(1,-1))
        with self.assertRaisesRegex(ValueError,'bool'):obj.joint_value_loss(p,p,m.float())


class SequenceTests(unittest.TestCase):
    def test_full_prefix_single_slot_legacy_loss_gradients_and_one_adam_step_match(self):
        for t in (1,3,31):
            ex=example(t,1);a=network();b=copy.deepcopy(a)
            la,parts=obj.joint_sequence_loss_with_parts(a,ex)
            lb,old=ref.rollin.sequence_loss_with_parts(b,ex)
            self.assertEqual(float(la),float(lb));la.backward();lb.backward()
            for pa,pb in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=0)
            for model in (a,b):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                torch.optim.Adam(model.parameters(),lr=.001).step()
            for pa,pb in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(pa,pb))
            self.assertEqual(parts['scene']['huber_numerator'],old['scene']['huber_numerator'])
            self.assertEqual(parts['joint_ranking']['denominator'],1)

    def test_parts_use_one_forward_per_time_and_reconstruct_loss(self):
        ex=example(3,3);net=network();calls=[]
        hook=net.register_forward_pre_hook(lambda *args:calls.append(1))
        loss,parts=obj.joint_sequence_loss_with_parts(net,ex);hook.remove()
        self.assertEqual(len(calls),3)
        n=sum(parts[x]['huber_numerator'] for x in ('scene','object'))
        d=sum(parts[x]['huber_denominator'] for x in ('scene','object'))
        rank=parts['joint_ranking']
        self.assertEqual(rank['denominator'],1)
        self.assertAlmostEqual(float(loss),n/d+.2*rank['numerator']/rank['denominator'],places=6)

    def test_birth_reset_and_time_causality_are_retained(self):
        ex=example(5,2);ex['resets'][2,1]=True
        altered=copy.deepcopy(ex);altered['values'][:2,1,:]+=100
        net=network().eval()
        with torch.no_grad():
            a=obj.sequence_scores(net,ex)[0];b=obj.sequence_scores(net,altered)[0]
        self.assertTrue(torch.equal(a[2:,1],b[2:,1]))
        future=copy.deepcopy(ex);future['values'][4,:,:]+=100
        with torch.no_grad():c=obj.sequence_scores(net,future)[0]
        self.assertTrue(torch.equal(a[:4],c[:4]))

    def test_entire_sequence_without_supervision_is_rejected_not_a_training_step(self):
        ex=example();ex['valid'][:]=False
        with self.assertRaisesRegex(ValueError,'sequence'):obj.joint_sequence_loss_with_parts(network(),ex)

    def test_variable_slot_count_preserves_axes_and_original_masks(self):
        for t,s in ((1,1),(3,5),(31,2)):
            ex=example(t,s);p,y,m=obj.sequence_scores(network(),ex)
            self.assertEqual(tuple(p.shape),(t,s,8))
            self.assertTrue(torch.equal(m,torch.as_tensor(ex['valid'])))
            self.assertTrue(torch.equal(y[m],torch.as_tensor(ex['targets'])[m]))


class ReuseAndReportingTests(unittest.TestCase):
    def test_npz_loader_preserves_original_time_slot_arrays_and_exact_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'targets.npz'
            examples={(r,s):example((1,3,31)[s],1+r%3) for r in range(16) for s in range(3)}
            np.savez_compressed(path,**{f'{r}_{s}_{k}':v for (r,s),ex in examples.items() for k,v in ex.items()})
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict(study.TARGETS,{31:digest}):
                loaded=study.load_targets(path,31)
                for key,ex in examples.items():
                    for name in study.FIELDS:np.testing.assert_equal(loaded[key][name],ex[name])
                path.write_bytes(path.read_bytes()+b'changed')
                with self.assertRaisesRegex(ValueError,'changed'):study.load_targets(path,31)

    @staticmethod
    def cohort():
        data={s:[(i,v,None) for i in ids for v in (0,1)] for s,ids in
              [('train',range(8)),('dev',range(8,10)),('test',range(10,12))]}
        rows=[]
        for split,items in data.items():
            for image,variant,_ in items:
                for arm,seeds in [('fixed-baseline',[None]),('common-theta',study.SEEDS),('theta',study.SEEDS),('pi',study.SEEDS)]:
                    for seed in seeds:rows.append(dict(split=split,image_id=image,variant=variant,seed=seed,arm=arm,
                        complete=True,mean_error=.4,mean_unknown=.2,calls=4,preprocess_pixels=4*640*640))
        return data,rows

    def test_reused_rows_keep_original_provenance_and_exact_direct_cohort(self):
        data,rows=self.cohort();old=copy.deepcopy(rows)
        selected=study.select_reused(rows,data)
        self.assertEqual(rows,old);self.assertEqual(len(selected),168)
        self.assertEqual(sum(r['arm']=='legacy-per-slot' for r in selected),72)
        self.assertTrue(all(r['evidence']=='REUSED' for r in selected))
        self.assertTrue(all(r['original_arm']=='theta' for r in selected if r['arm']=='legacy-per-slot'))
        with self.assertRaisesRegex(ValueError,'cohort'):study.select_reused(rows+[rows[0]],data)
        with self.assertRaisesRegex(ValueError,'references'):study.select_reused(rows[1:],data)

    def test_comparison_keeps_absolute_controls_and_pairs_with_theta_not_pi(self):
        data,old=self.cohort();rows=study.select_reused(old,data)
        new=[dict(r,arm='joint',evidence='NEW',mean_error=.3,calls=5,preprocess_pixels=5*640*640)
             for r in rows if r['arm']=='legacy-per-slot']
        result=study.compare(rows+new)
        self.assertEqual(len(result['absolute']),12)
        self.assertEqual(len(result['pairs']),36)
        for r in result['contrasts']:
            self.assertAlmostEqual(r['joint_minus_legacy']['mean_error'],-.1)
            self.assertEqual(r['joint_minus_legacy']['calls'],1)
        self.assertTrue(result['no_new_holdout']);self.assertTrue(result['no_activation'])

    def test_cut_diagnostic_reports_archive_ranks_not_runtime_actions(self):
        ex=example(3,2);net=network().eval().requires_grad_(False)
        rows=study.cut_diagnostics(net,{(0,1):ex},31,'joint')
        self.assertEqual(len(rows),1)
        r=rows[0];self.assertEqual(r['time'],2)
        self.assertEqual(r['basis'],'offline-original-prefix-batch-slots-not-runtime-choice')
        with torch.inference_mode():p,y,m=obj.sequence_scores(net,ex)
        s,h=r['selected'];self.assertTrue(m[2,s,h])
        self.assertAlmostEqual(r['regret'],float(y[2][m[2]].max()-y[2,s,h]),places=6)


if __name__ == '__main__':
    unittest.main()