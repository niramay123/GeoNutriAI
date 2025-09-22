import { useState } from 'react';
import { differenceInMonths } from 'date-fns';
import { supabase } from '@/integrations/supabase/client';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { toast } from '@/components/ui/use-toast';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog';

interface AddGrowthRecordModalProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  child?: {
    id: string; // UUID
    dob?: string;
    gender?: 'male' | 'female';
  };
}

const AddGrowthRecordModal: React.FC<AddGrowthRecordModalProps> = ({ isOpen, onOpenChange, child }) => {
  const [formData, setFormData] = useState({
    date: '',
    weight: '',
    height: '',
    povertyIndex: '',
    sanitationIndex: '',
    birthDefect: '',
    mealsPerDay: '',
  });

  const [isLoading, setIsLoading] = useState(false);

  if (!child || !child.dob) return null;

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const { id, value } = e.target;
    setFormData((prev) => ({ ...prev, [id]: value }));
  };

  const isValidUUID = (uuid: string) => /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/.test(uuid);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoading(true);

    try {
      // Validate child ID
      if (!child.id || !isValidUUID(child.id)) {
        throw new Error('Invalid Child ID. Please select a valid child.');
      }

      const ageMonths = differenceInMonths(new Date(formData.date), new Date(child.dob));

      const payload = {
        age_months: ageMonths,
        sex: child.gender,
        height_cm: Number(formData.height),
        weight_kg: Number(formData.weight),
        poverty_index: Number(formData.povertyIndex),
        sanitation_index: Number(formData.sanitationIndex),
        birth_defect: formData.birthDefect,
        meals_per_day: Number(formData.mealsPerDay),
        sam_threshold: 0.3, // optional
      };

      // Call prediction API
      const res = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) throw new Error('Prediction API failed');

      const data = await res.json();
      const status = data.RF_pred;
      const probabilities = data.RF_probs;

      // Insert into Supabase
      const { error } = await supabase.from('growth_records').insert([
        {
          child_id: child.id, // UUID
          date: formData.date,
          weight: Number(formData.weight),
          height: Number(formData.height),
          malnutrition_status: status,
          probabilities,
        },
      ]);

      if (error) throw error;

      toast({ title: 'Record Added', description: 'Growth record saved with prediction.' });
      onOpenChange(false);
      setFormData({ date: '', weight: '', height: '', povertyIndex: '', sanitationIndex: '', birthDefect: '', mealsPerDay: '' });
    } catch (err: any) {
      toast({ title: 'Error', description: err.message, variant: 'destructive' });
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Add Growth Record</DialogTitle>
        </DialogHeader>

        <form className="space-y-4" onSubmit={handleSubmit}>
          <div className="grid grid-cols-2 gap-4">
            <div className="space-y-2">
              <Label htmlFor="date">Date</Label>
              <Input id="date" type="date" value={formData.date} onChange={handleChange} required />
            </div>
            <div className="space-y-2">
              <Label htmlFor="weight">Weight (kg)</Label>
              <Input id="weight" type="number" step="0.1" value={formData.weight} onChange={handleChange} required />
            </div>
            <div className="space-y-2">
              <Label htmlFor="height">Height (cm)</Label>
              <Input id="height" type="number" step="0.1" value={formData.height} onChange={handleChange} required />
            </div>
            <div className="space-y-2">
              <Label htmlFor="povertyIndex">Poverty Index</Label>
              <Input id="povertyIndex" type="number" step="0.01" value={formData.povertyIndex} onChange={handleChange} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="sanitationIndex">Sanitation Index</Label>
              <Input id="sanitationIndex" type="number" step="0.01" value={formData.sanitationIndex} onChange={handleChange} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="birthDefect">Birth Defect</Label>
              <Input id="birthDefect" type="text" placeholder="none" value={formData.birthDefect} onChange={handleChange} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="mealsPerDay">Meals Per Day</Label>
              <Input id="mealsPerDay" type="number" value={formData.mealsPerDay} onChange={handleChange} />
            </div>
          </div>

          <DialogFooter>
            <Button type="submit" disabled={isLoading}>
              {isLoading ? 'Adding...' : 'Add Record'}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
};

export default AddGrowthRecordModal;
