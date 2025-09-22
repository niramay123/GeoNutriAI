import { useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { Badge } from '@/components/ui/badge';
import { PlusCircle, MapPin, Calendar } from 'lucide-react';
import AddGrowthRecordModal from '@/components/AddGrowthRecordModal';
import { format, differenceInMonths } from 'date-fns';
import { supabase } from '@/integrations/supabase/client';
import NutritionRecommendations from '@/components/NutritionRecommendations';

const getBadgeColor = (status: string) => {
  switch (status) {
    case 'sam': return 'bg-red-500 hover:bg-red-600 text-white';
    case 'mam': return 'bg-yellow-500 hover:bg-yellow-600 text-white';
    case 'normal': return 'bg-green-500 hover:bg-green-600 text-white';
    default: return 'bg-gray-500 hover:bg-gray-600 text-white';
  }
};

const fetchChildById = async (id?: string) => {
  if (!id) return null;
  const { data, error } = await supabase
    .from('children')
    .select('*')
    .eq('id', id)
    .maybeSingle();
  if (error) throw error;
  return data;
};

const fetchGrowthRecords = async (childId: string) => {
  const { data, error } = await supabase
    .from('growth_records')
    .select('*')
    .eq('child_id', childId)
    .order('date', { ascending: false });
  if (error) throw error;
  return data || [];
};

const ChildDetail = () => {
  const { id } = useParams<{ id: string }>();
  const queryClient = useQueryClient();
  const navigate = useNavigate();

  const [showAddRecord, setShowAddRecord] = useState(false);

  // Fetch child
  const { data: child, isLoading, error } = useQuery({
    queryKey: ['child', id],
    queryFn: () => fetchChildById(id),
    enabled: !!id,
  });

  // Fetch growth records
  const { data: growthRecords = [] } = useQuery({
    queryKey: ['growth_records', id],
    queryFn: () => fetchGrowthRecords(id!),
    enabled: !!id,
  });

  if (isLoading) return <div className="text-center py-12">Loading child data...</div>;
  if (error || !child) return <div className="text-center py-12 text-red-500">{error ? 'Error loading child data.' : 'Child not found.'}</div>;

  const childAge = differenceInMonths(new Date(), new Date(child.dob));
  const ageYears = Math.floor(childAge / 12);
  const ageMonths = childAge % 12;

  // Rows simplified: only model output
  const rows = growthRecords.map((rec: any) => ({
    ...rec,
    formattedDate: format(new Date(rec.date), 'dd MMM yyyy'),
    status: rec.malnutrition_status, // use RF_pred directly
    probabilities: rec.probabilities,
  }));

  return (
    <div className="space-y-6">
      {/* Child Info */}
      <Card>
        <CardHeader>
          <CardTitle className="text-3xl flex items-center gap-2">
            {child.name}
            {child.status && <Badge className={getBadgeColor(child.status)}>{child.status}</Badge>}
          </CardTitle>
          <CardDescription className="space-y-2">
            <div className="flex items-center gap-4 text-sm">
              <span className="flex items-center gap-1">
                <Calendar className="h-4 w-4" />
                {ageYears > 0 ? `${ageYears}y ` : ''}{ageMonths}m old {child.gender}
              </span>
              <span className="flex items-center gap-1">
                <MapPin className="h-4 w-4" />
                {child.village}
              </span>
            </div>
            <div className="text-xs bg-muted/50 px-2 py-1 rounded w-fit">{child.awc_center}</div>
            <p className="text-sm">Born: {format(new Date(child.dob), 'dd MMM yyyy')}</p>
          </CardDescription>
        </CardHeader>
      </Card>

      {/* Growth Records Table */}
      <Card>
        <CardHeader className="flex flex-row justify-between items-center">
          <div>
            <CardTitle>Growth Records (Model Output)</CardTitle>
            <CardDescription>
              Only the prediction model output (RF_pred and probabilities) is shown here.
            </CardDescription>
          </div>
          <Button onClick={() => setShowAddRecord(true)}>
            <PlusCircle className="mr-2 h-4 w-4" />
            Add Record
          </Button>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Date</TableHead>
                <TableHead>Weight (kg)</TableHead>
                <TableHead>Height (cm)</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Probabilities</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={5} className="text-center">
                    No growth records available.
                  </TableCell>
                </TableRow>
              ) : (
                rows.map((rec) => (
                  <TableRow key={rec.id}>
                    <TableCell>{rec.formattedDate}</TableCell>
                    <TableCell>{rec.weight}</TableCell>
                    <TableCell>{rec.height}</TableCell>
                    <TableCell>
                      <Badge className={getBadgeColor(rec.status)}>{rec.status}</Badge>
                    </TableCell>
                    <TableCell>
                      <pre className="text-xs">{JSON.stringify(rec.probabilities, null, 2)}</pre>
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      {/* Add Record Modal */}
      {child.id && (
        <AddGrowthRecordModal
          isOpen={showAddRecord}
          onOpenChange={(open) => {
            setShowAddRecord(open);
            if (!open) queryClient.invalidateQueries({ queryKey: ['growth_records', id] });
          }}
          child={{ id: child.id, dob: child.dob, gender: child.gender as 'male' | 'female' }}
        />
      )}
    </div>
  );
};

export default ChildDetail;
